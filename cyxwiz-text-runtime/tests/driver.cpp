#include "driver.h"

#if defined(CYXWIZ_TEXT_RUNTIME_WITH_VULKAN) && defined(_WIN32)

#include "imports.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>

namespace {

struct Piece {
    uint64_t bytes = 0;
    bool passing = false;
};

std::mutex g_lock;  // of the next three
std::map<VkDevice, VkPhysicalDevice> g_cards;
std::map<VkDeviceMemory, Piece> g_pieces;
driver::Memory g_taken;

std::atomic<int64_t> g_given{-1};
std::atomic<uint64_t> g_not_given{0};
std::atomic<bool> g_full{false};
std::atomic<uint64_t> g_largest{0};
std::atomic<uint64_t> g_shared{0};
std::atomic<uint32_t> g_shared_by{0};
std::atomic<VkResult> g_answer{VK_SUCCESS};
std::atomic<bool> g_build_fails{false};
std::function<void()> g_meanwhile;  // set before the one above
std::atomic<uint64_t> g_jobs{0};

PFN_vkGetInstanceProcAddr g_find = nullptr;
bool g_stands = false;

// The loader's own function, good for every card.
template <typename Function>
Function Real(const char* name) {
    return reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("vulkan-1.dll"), name)));
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice card, const VkDeviceCreateInfo* wanted, const VkAllocationCallbacks* memory,
                                            VkDevice* device) {
    const VkResult made = Real<PFN_vkCreateDevice>("vkCreateDevice")(card, wanted, memory, device);
    const std::lock_guard<std::mutex> lock(g_lock);
    if (made == VK_SUCCESS) g_cards[*device] = card;
    return made;
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice device, const VkMemoryAllocateInfo* wanted, const VkAllocationCallbacks* memory,
                                              VkDeviceMemory* piece) {
    if (g_given >= 0 && g_given.fetch_sub(1) <= 0) {
        g_given = 0;
        g_not_given.fetch_add(1);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkResult taken = Real<PFN_vkAllocateMemory>("vkAllocateMemory")(device, wanted, memory, piece);
    if (taken != VK_SUCCESS) return taken;
    const std::lock_guard<std::mutex> lock(g_lock);
    VkPhysicalDeviceMemoryProperties kinds = {};
    Real<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties")(g_cards[device], &kinds);
    // The library wants memory the processor reads fast for what passes through, and for nothing else
    const bool passing = (kinds.memoryTypes[wanted->memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    g_pieces[*piece] = {wanted->allocationSize, passing};
    ++g_taken.times;
    (passing ? g_taken.passing : g_taken.tables) += wanted->allocationSize;
    return taken;
}

VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice device, VkDeviceMemory piece, const VkAllocationCallbacks* memory) {
    {
        const std::lock_guard<std::mutex> lock(g_lock);
        const auto found = g_pieces.find(piece);
        if (found != g_pieces.end()) {
            (found->second.passing ? g_taken.passing : g_taken.tables) -= found->second.bytes;
            g_pieces.erase(found);
        }
    }
    Real<PFN_vkFreeMemory>("vkFreeMemory")(device, piece, memory);
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* jobs, VkFence fence) {
    g_jobs.fetch_add(1);
    return g_answer != VK_SUCCESS ? g_answer.load() : Real<PFN_vkQueueSubmit>("vkQueueSubmit")(queue, count, jobs, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                      const VkComputePipelineCreateInfo* wanted, const VkAllocationCallbacks* memory,
                                                      VkPipeline* built) {
    if (g_build_fails.exchange(false)) {
        g_meanwhile();
        std::fill_n(built, count, VkPipeline{});
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return Real<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(device, cache, count, wanted, memory, built);
}

// What is chained behind a question, by its type; null: not asked.
template <typename Answer>
Answer* Chained(void* next, VkStructureType type) {
    for (auto* one = static_cast<VkBaseOutStructure*>(next); one != nullptr; one = one->pNext)
        if (one->sType == type) return reinterpret_cast<Answer*>(one);
    return nullptr;
}

VKAPI_ATTR void VKAPI_CALL MemoryProperties(VkPhysicalDevice card, VkPhysicalDeviceMemoryProperties2* all) {
    Real<PFN_vkGetPhysicalDeviceMemoryProperties2>("vkGetPhysicalDeviceMemoryProperties2")(card, all);
    auto* const budget =
        Chained<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(all->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
    if (g_full && budget != nullptr) std::copy(std::begin(budget->heapBudget), std::end(budget->heapBudget), std::begin(budget->heapUsage));
}

VKAPI_ATTR void VKAPI_CALL Properties(VkPhysicalDevice card, VkPhysicalDeviceProperties2* all) {
    Real<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2")(card, all);
    if (g_shared != 0 && all->properties.vendorID == g_shared_by)
        all->properties.limits.maxComputeSharedMemorySize = static_cast<uint32_t>(g_shared);
    if (g_largest == 0) return;
    auto* const buffers = Chained<VkPhysicalDeviceMaintenance4Properties>(all->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES);
    auto* const pieces = Chained<VkPhysicalDeviceMaintenance3Properties>(all->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES);
    if (buffers != nullptr) buffers->maxBufferSize = g_largest;
    if (pieces != nullptr) pieces->maxMemoryAllocationSize = g_largest;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL FindOfDevice(VkDevice device, const char* name);

// The function of this file that stands in front of Vulkan's `name`; null: none does.
PFN_vkVoidFunction Before(const char* name) {
    const struct {
        const char* name;
        PFN_vkVoidFunction function;
    } all[] = {{"vkGetDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&FindOfDevice)},
               {"vkCreateDevice", reinterpret_cast<PFN_vkVoidFunction>(&CreateDevice)},
               {"vkAllocateMemory", reinterpret_cast<PFN_vkVoidFunction>(&AllocateMemory)},
               {"vkFreeMemory", reinterpret_cast<PFN_vkVoidFunction>(&FreeMemory)},
               {"vkQueueSubmit", reinterpret_cast<PFN_vkVoidFunction>(&QueueSubmit)},
               {"vkCreateComputePipelines", reinterpret_cast<PFN_vkVoidFunction>(&CreateComputePipelines)},
               {"vkGetPhysicalDeviceMemoryProperties2", reinterpret_cast<PFN_vkVoidFunction>(&MemoryProperties)},
               {"vkGetPhysicalDeviceProperties2", reinterpret_cast<PFN_vkVoidFunction>(&Properties)}};
    for (const auto& one : all)
        if (std::strcmp(one.name, name) == 0) return one.function;
    return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL FindOfDevice(VkDevice device, const char* name) {
    const PFN_vkVoidFunction before = Before(name);
    return before != nullptr ? before : Real<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr")(device, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL FindOfInstance(VkInstance instance, const char* name) {
    const PFN_vkVoidFunction before = Before(name);
    return before != nullptr ? before : g_find(instance, name);
}

}  // namespace

bool driver::StandBetween(const ModuleFile& file) {
    // Never taken back: the file stays loaded, and keeps what it was given here
    auto* const imports = new Imports(file.handle);
    imports->Point("vkGetInstanceProcAddr", g_find, &FindOfInstance);
    g_stands = imports->Changes() == 1;
    return g_stands;
}

driver::Memory driver::Taken() {
    const std::lock_guard<std::mutex> lock(g_lock);
    return g_taken;
}

void driver::GiveOnly(int64_t pieces) {
    g_not_given = 0;
    g_given = pieces;
}

uint64_t driver::NotGiven() { return g_not_given; }
uint64_t driver::Jobs() { return g_jobs; }
void driver::FillCards(bool full) { g_full = full; }
void driver::LimitBuffers(uint64_t bytes) { g_largest = bytes; }
void driver::LimitShared(uint32_t vendor_id, uint64_t bytes) {
    g_shared_by = vendor_id;
    g_shared = bytes;
}
void driver::FailJobs(Answer answer) { g_answer = answer == Answer::CardLost ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DEVICE_MEMORY; }
void driver::FailBuild(const std::function<void()>& meanwhile) {
    g_meanwhile = meanwhile;
    g_build_fails = true;
}

#else

namespace {
bool g_stands = false;
}

bool driver::StandBetween(const ModuleFile&) { return false; }
driver::Memory driver::Taken() { return {}; }
void driver::GiveOnly(int64_t) {}
uint64_t driver::NotGiven() { return 0; }
uint64_t driver::Jobs() { return 0; }
void driver::FillCards(bool) {}
void driver::LimitBuffers(uint64_t) {}
void driver::LimitShared(uint32_t, uint64_t) {}
void driver::FailJobs(Answer) {}
void driver::FailBuild(const std::function<void()>&) {}

#endif

bool driver::Stands() { return g_stands; }
