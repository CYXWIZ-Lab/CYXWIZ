#include "cards.h"

#include "cyxwiz_text_runtime.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace cyxwiz::text_runtime {

namespace {

// Of the library underneath.
constexpr uint32_t kOldestVulkan = VK_API_VERSION_1_2;

struct Vulkan {
    PFN_vkEnumeratePhysicalDevices list = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 properties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties extensions = nullptr;
};

Vulkan g_vulkan;

template <typename Function>
bool Find(VkInstance instance, const char* name, Function& function) {
    function = reinterpret_cast<Function>(vkGetInstanceProcAddr(instance, name));
    return function != nullptr;
}

// Of two calls for a list: its length, then the list. Empty when the driver gives none.
template <typename Item, typename Call>
std::vector<Item> ListOf(const Call& call) {
    std::vector<Item> items;
    uint32_t count = 0;
    if (call(&count, nullptr) < 0 || count == 0) return items;
    items.resize(count);
    if (call(&count, items.data()) < 0) count = 0;
    items.resize((std::min)(static_cast<size_t>(count), items.size()));
    return items;
}

// Puts `next` behind `all`, in front of what is there.
template <typename Answer>
void Chain(VkPhysicalDeviceProperties2& all, Answer& next, VkStructureType type) {
    next.sType = type;
    next.pNext = all.pNext;
    all.pNext = &next;
}

Card Describe(VkPhysicalDevice device) {
    const auto extensions = ListOf<VkExtensionProperties>(
        [&](uint32_t* count, VkExtensionProperties* items) { return g_vulkan.extensions(device, nullptr, count, items); });
    const auto has = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
                           [&](const VkExtensionProperties& extension) { return std::strcmp(extension.extensionName, name) == 0; });
    };
    VkPhysicalDeviceProperties2 all = {};
    all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceIDProperties ids = {};
    Chain(all, ids, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES);
    VkPhysicalDeviceDriverProperties driver = {};
    Chain(all, driver, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES);
    VkPhysicalDeviceSubgroupProperties subgroups = {};
    Chain(all, subgroups, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    VkPhysicalDeviceMaintenance3Properties pieces = {};
    Chain(all, pieces, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES);
    // The rest may be asked of a driver that knows it only; else it stays 0
    VkPhysicalDeviceMaintenance4Properties buffers = {};
    if (has(VK_KHR_MAINTENANCE_4_EXTENSION_NAME)) Chain(all, buffers, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES);
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {};
    const bool tells_pci = has(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    if (tells_pci) Chain(all, pci, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT);
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sizes = {};
    if (has(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) && has(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME))
        Chain(all, sizes, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT);
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV nvidia = {};
    const bool is_nvidia = has(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
    if (is_nvidia) Chain(all, nvidia, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV);
    VkPhysicalDeviceShaderCoreProperties2AMD amd = {};
    const bool is_amd = has(VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME);
    if (is_amd) Chain(all, amd, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD);
    g_vulkan.properties(device, &all);

    Card card;
    card.device = device;
    card.name = all.properties.deviceName;
    card.tells_budget = has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    DeviceIdentity& identity = card.identity;
    identity.known = CYXWIZ_TEXT_RUNTIME_KNOWS_NUMBERS | CYXWIZ_TEXT_RUNTIME_KNOWS_UUID;
    identity.kind = all.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? CYXWIZ_TEXT_RUNTIME_KIND_CARD
                    : all.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN
                                                                                          : CYXWIZ_TEXT_RUNTIME_KIND_NOT_TOLD;
    identity.vendor_id = all.properties.vendorID;
    identity.device_id = all.properties.deviceID;
    static_assert(sizeof(identity.uuid) == VK_UUID_SIZE && sizeof(identity.luid) == VK_LUID_SIZE);
    std::memcpy(identity.uuid, ids.deviceUUID, sizeof(identity.uuid));
    if (ids.deviceLUIDValid == VK_TRUE) {
        identity.known |= CYXWIZ_TEXT_RUNTIME_KNOWS_LUID;
        std::memcpy(identity.luid, ids.deviceLUID, sizeof(identity.luid));
    }
    if (tells_pci) {
        identity.known |= CYXWIZ_TEXT_RUNTIME_KNOWS_PCI;
        identity.pci_domain = pci.pciDomain;
        identity.pci_bus = pci.pciBus;
        identity.pci_device = pci.pciDevice;
        identity.pci_function = pci.pciFunction;
        char text[48];
        std::snprintf(text, sizeof(text), "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
        card.pci = text;
    }

    // As ggml_vk_get_device() and get_device_architecture() of the library read them
    CardLimits& limits = card.limits;
    limits.maker = identity.vendor_id;
    limits.built_in = identity.kind == CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN;
    limits.amd_gcn = limits.maker == kAmd && has(VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME) && sizes.minSubgroupSize == 64 &&
                     sizes.maxSubgroupSize == 64;
    limits.one_tile = limits.maker == kApple || driver.driverID == VK_DRIVER_ID_MESA_HONEYKRISP;
    limits.subgroup = subgroups.subgroupSize;
    if (is_nvidia) limits.cores = nvidia.shaderSMCount;
    else if (is_amd)
        limits.cores = amd.activeComputeUnitCount;
    else if (limits.maker == kIntel)
        limits.cores = CoresOfIntel(identity.device_id);
    // Intel's newest kind has groups of 16 at least; the others are given twice the work
    if (limits.cores != 0) limits.attention_cores = limits.cores * (limits.maker == kIntel && sizes.minSubgroupSize != 16 ? 2 : 1);
    limits.shared_bytes = all.properties.limits.maxComputeSharedMemorySize;
    limits.table_bytes = all.properties.limits.maxStorageBufferRange;
    limits.buffer_bytes = pieces.maxMemoryAllocationSize;
    if (buffers.maxBufferSize != 0) limits.buffer_bytes = (std::min)(limits.buffer_bytes, uint64_t{buffers.maxBufferSize});
    return card;
}

}  // namespace

std::string FindCards(std::vector<Card>& cards) {
    const std::string too_old = "its Vulkan is older than 1.2";
    PFN_vkEnumerateInstanceVersion version_of = nullptr;
    PFN_vkCreateInstance create = nullptr;
    uint32_t version = 0;
    if (!Find(nullptr, "vkEnumerateInstanceVersion", version_of) || !Find(nullptr, "vkCreateInstance", create) ||
        version_of(&version) != VK_SUCCESS || version < kOldestVulkan)
        return too_old;

    VkApplicationInfo about = {};
    about.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    about.apiVersion = kOldestVulkan;
    VkInstanceCreateInfo wanted = {};
    wanted.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    wanted.pApplicationInfo = &about;
    VkInstance instance = nullptr;
    const VkResult made = create(&wanted, nullptr, &instance);
    if (made == VK_ERROR_INCOMPATIBLE_DRIVER) return "it has no Vulkan driver";
    if (made != VK_SUCCESS) return "its Vulkan does not start (error " + std::to_string(static_cast<int>(made)) + ")";
    if (!Find(instance, "vkEnumeratePhysicalDevices", g_vulkan.list) || !Find(instance, "vkGetPhysicalDeviceProperties2", g_vulkan.properties) ||
        !Find(instance, "vkGetPhysicalDeviceMemoryProperties2", g_vulkan.memory) ||
        !Find(instance, "vkEnumerateDeviceExtensionProperties", g_vulkan.extensions))
        return too_old;

    const auto devices =
        ListOf<VkPhysicalDevice>([&](uint32_t* count, VkPhysicalDevice* items) { return g_vulkan.list(instance, count, items); });
    if (devices.empty()) return "its Vulkan driver lists none";
    for (const VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties2 all = {};
        all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        g_vulkan.properties(device, &all);
        if (all.properties.apiVersion >= kOldestVulkan) cards.push_back(Describe(device));
    }
    return cards.empty() ? "its graphics drivers are made for a Vulkan older than 1.2" : std::string();
}

Memory MemoryOf(const Card& card) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 all = {};
    all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    if (card.tells_budget) all.pNext = &budget;
    g_vulkan.memory(static_cast<VkPhysicalDevice>(card.device), &all);

    const auto heap = [&](uint32_t number) {
        const uint64_t bytes = all.memoryProperties.memoryHeaps[number].size;
        // What this program uses is part of its budget; the budget may be larger than the heap
        const uint64_t left = budget.heapBudget[number] > budget.heapUsage[number] ? budget.heapBudget[number] - budget.heapUsage[number] : 0;
        return Memory{bytes, card.tells_budget, card.tells_budget ? (std::min)(bytes, left) : 0};
    };
    Memory memory;
    memory.tells_free = card.tells_budget;
    if (card.identity.kind == CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN) {
        for (uint32_t i = 0; i < all.memoryProperties.memoryHeapCount; ++i) {
            const Memory one = heap(i);
            memory.bytes += one.bytes;
            memory.free_bytes += one.free_bytes;
        }
        // It is the computer's memory, and others use it too
        const Memory computer = ComputerMemory();
        if (computer.bytes != 0) memory.bytes = (std::min)(memory.bytes, computer.bytes);
        if (computer.tells_free) {
            memory.free_bytes = (std::min)(card.tells_budget ? memory.free_bytes : memory.bytes, computer.free_bytes);
            memory.tells_free = true;
        }
        return memory;
    }
    // The largest piece of its own. Some drivers tell a small second one, which is a part of the first that the
    // processor can see
    for (uint32_t i = 0; i < all.memoryProperties.memoryHeapCount; ++i) {
        if ((all.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) continue;
        const Memory one = heap(i);
        if (one.bytes > memory.bytes) memory = one;
    }
    return memory;
}

}  // namespace cyxwiz::text_runtime
