#pragma once

// The computer the module runs on.

#include <cstdint>
#include <string>

namespace cyxwiz::text_runtime {

struct Memory {
    uint64_t bytes = 0;  // all there is; 0: it cannot be told
    // Now. None free is not the same as not told
    bool tells_free = false;
    uint64_t free_bytes = 0;
};

Memory ComputerMemory();

// Cores this process may run on, counting a core once however many threads it
// runs at a time. At least 1.
uint32_t PhysicalCores();

// Of the processor.
std::string DeviceName();

// Keeps this module file, and the libraries it uses, loaded until the program ends.
void StayLoaded();

}  // namespace cyxwiz::text_runtime
