#include "card_memory.h"

#if defined(CYXWIZ_TEXT_RUNTIME_WITH_VULKAN)

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstring>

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

namespace {

// Opened at run time: the test program also runs where there is no Vulkan. Never closed
struct Loader {
    Loader() {
#if defined(_WIN32)
        HMODULE library = LoadLibraryA("vulkan-1.dll");
        if (library != nullptr)
            find = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(library, "vkGetInstanceProcAddr")));
#else
        void* library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (library != nullptr) find = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library, "vkGetInstanceProcAddr"));
#endif
        if (find == nullptr) return;
        const auto create = reinterpret_cast<PFN_vkCreateInstance>(find(nullptr, "vkCreateInstance"));
        VkApplicationInfo about = {};
        about.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        about.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo wanted = {};
        wanted.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        wanted.pApplicationInfo = &about;
        if (create == nullptr || create(&wanted, nullptr, &instance) != VK_SUCCESS) return;
        Get("vkGetPhysicalDeviceProperties2", properties);
        Get("vkGetPhysicalDeviceMemoryProperties2", memory);
        Get("vkGetPhysicalDeviceFeatures2", features);
        Get("vkEnumerateDeviceExtensionProperties", extensions);
        PFN_vkEnumeratePhysicalDevices list = nullptr;
        Get("vkEnumeratePhysicalDevices", list);
        uint32_t count = 0;
        list(instance, &count, nullptr);
        devices.resize(count);
        list(instance, &count, devices.data());
    }

    template <typename Function>
    void Get(const char* name, Function& function) const {
        function = reinterpret_cast<Function>(find(instance, name));
    }

    bool Has(VkPhysicalDevice device, const char* name) const {
        uint32_t count = 0;
        extensions(device, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> all(count);
        extensions(device, nullptr, &count, all.data());
        return std::any_of(all.begin(), all.end(), [&](const VkExtensionProperties& one) { return std::strcmp(one.extensionName, name) == 0; });
    }

    PFN_vkGetInstanceProcAddr find = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 properties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 features = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties extensions = nullptr;
    VkInstance instance = nullptr;
    std::vector<VkPhysicalDevice> devices;
};

const Loader& TheLoader() {
    static const Loader* const loader = new Loader;
    return *loader;
}

SeenCard See(const Loader& vulkan, VkPhysicalDevice device) {
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {};
    pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    VkPhysicalDeviceIDProperties ids = {};
    ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 all = {};
    all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    all.pNext = &ids;
    const bool tells_pci = vulkan.Has(device, "VK_EXT_pci_bus_info");
    if (tells_pci) ids.pNext = &pci;
    vulkan.properties(device, &all);
    SeenCard card;
    card.name = all.properties.deviceName;
    card.kind = all.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1u
                : all.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2u
                                                                                      : 0u;
    card.vendor_id = all.properties.vendorID;
    card.device_id = all.properties.deviceID;
    card.shared_by_a_group = all.properties.limits.maxComputeSharedMemorySize;
    if (card.kind != 0 && all.properties.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan11Features newer = {};
        newer.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 features = {};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &newer;
        vulkan.features(device, &features);
        card.usable = newer.storageBuffer16BitAccess == VK_TRUE;
    }
    card.uuid.assign(std::begin(ids.deviceUUID), std::end(ids.deviceUUID));
    if (ids.deviceLUIDValid == VK_TRUE) card.luid.assign(std::begin(ids.deviceLUID), std::end(ids.deviceLUID));
    if (tells_pci) card.pci = {pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction};
    VkPhysicalDeviceMemoryProperties2 memory = {};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    vulkan.memory(device, &memory);
    for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i) {
        const VkMemoryHeap& heap = memory.memoryProperties.memoryHeaps[i];
        card.shared_memory += heap.size;
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) card.own_memory = (std::max)(card.own_memory, static_cast<uint64_t>(heap.size));
    }
    return card;
}

}  // namespace

std::vector<SeenCard> SeeCards() {
    std::vector<SeenCard> cards;
    for (const VkPhysicalDevice device : TheLoader().devices) cards.push_back(See(TheLoader(), device));
    return cards;
}

uint64_t CardBytes(const std::vector<unsigned char>& uuid, bool& told) {
    const Loader& vulkan = TheLoader();
    told = false;
    uint64_t bytes = 0;
    for (const VkPhysicalDevice device : vulkan.devices) {
        if (See(vulkan, device).uuid != uuid || !vulkan.Has(device, "VK_EXT_memory_budget")) continue;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 memory = {};
        memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        memory.pNext = &budget;
        vulkan.memory(device, &memory);
        // The largest heap of its own alone: what lies in the window the processor can write to is counted there as well
        VkDeviceSize largest = 0;
        for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i) {
            const VkMemoryHeap& heap = memory.memoryProperties.memoryHeaps[i];
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 || heap.size <= largest) continue;
            largest = heap.size;
            bytes = budget.heapUsage[i];
        }
        told = true;
        break;
    }
    return bytes;
}

#else

std::vector<SeenCard> SeeCards() { return {}; }

uint64_t CardBytes(const std::vector<unsigned char>&, bool& told) {
    told = false;
    return 0;
}

#endif
