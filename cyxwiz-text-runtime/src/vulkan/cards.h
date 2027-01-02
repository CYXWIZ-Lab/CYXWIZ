#pragma once

// The graphics cards as the system's Vulkan tells them: which hardware each
// one is, and its memory. The library underneath gives out a name only, and
// counts memory it cannot use.

#include "device.h"
#include "hardware.h"
#include "library_rules.h"

#include <string>
#include <vector>

namespace cyxwiz::text_runtime {

struct Card {
    std::string name;
    std::string pci;  // "0000:01:00.0", as the library writes it; empty: not told
    DeviceIdentity identity;
    CardLimits limits;
    void* device = nullptr;     // Vulkan's
    bool tells_budget = false;  // the driver says how much of its memory is free
};

// Starts Vulkan for the rest of the program and fills `cards`, in the driver's order. Gives in words why there is none;
// empty when there is one. Called once.
std::string FindCards(std::vector<Card>& cards);

// Now.
Memory MemoryOf(const Card& card);

}  // namespace cyxwiz::text_runtime
