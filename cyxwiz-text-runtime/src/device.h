#pragma once

// The computer a processor part computes on.

#include <cstdint>
#include <string>

namespace cyxwiz::text_runtime {

struct Memory {
    uint64_t bytes = 0;       // of the computer; 0: it cannot be told
    uint64_t free_bytes = 0;  // now; 0: it cannot be told
};

Memory ComputerMemory();

// Cores this process may run on, counting a core once however many threads it
// runs at a time. At least 1.
uint32_t PhysicalCores();

std::string DeviceName();

#if defined(CYXWIZ_TEXT_RUNTIME_OPENMP)
// Keeps this module file, and with it OpenMP's, loaded until the program ends:
// OpenMP's threads wait for more work after the last job and cannot be ended,
// and a program that unloads the file under them crashes.
void StayLoaded();
#endif

}  // namespace cyxwiz::text_runtime
