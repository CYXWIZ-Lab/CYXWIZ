#pragma once

// What the computer's Vulkan says of its graphics cards, read by the tests
// themselves: to hold against what the module says of them.

#include <cstdint>
#include <string>
#include <vector>

struct SeenCard {
    std::string name;
    uint32_t kind = 0;  // as in the interface: 1 a card of its own, 2 built in, 0 another
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::vector<unsigned char> uuid;
    std::vector<unsigned char> luid;  // empty: the driver tells none
    std::vector<uint32_t> pci;        // domain, bus, device, function; empty: the driver tells none
    uint64_t own_memory = 0;          // the largest piece of it
    uint64_t shared_memory = 0;       // all there is, of both kinds
    uint64_t shared_by_a_group = 0;   // bytes one group of work has for all its members
    bool usable = false;              // of a kind the file lists: its own or built in, and with what the library needs of all
};

// Empty without a Vulkan driver, and in a build without the file for graphics cards.
std::vector<SeenCard> SeeCards();

// Bytes of the card's own memory this process has taken, by its driver; `told` false when it does not say.
uint64_t CardBytes(const std::vector<unsigned char>& uuid, bool& told);
