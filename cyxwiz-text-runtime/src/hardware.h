#pragma once

// Where a runtime's numbers lie, and what computes them: the one place in
// which a module file for the processor differs from the one for graphics
// cards. Each file is linked with one of two sources for what is declared here:
// hardware_cpu.cpp (the computer's memory, the library's processor code) or
// vulkan/hardware_vulkan.cpp (a card's memory, the library's Vulkan code).

#include "device.h"
#include "graph.h"
#include "inputs.h"
#include "memory.h"
#include "program.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::text_runtime {

// The `part` of the interface's info.
extern const char* const kPartName;
// The file for graphics cards: the numbers lie in the card's memory, beside the
// computer's; the first job is slow, because the driver builds its programs then.
extern const bool kGraphicsCards;

// ---- The devices of this part --------------------------------------------------
// The processor is the only one of its part, number 0. Each of these throws
// Refused for a number that is no device, and Failed.

// Which hardware a device is: the fields of cyxwiz_text_runtime_device with the same names.
struct DeviceIdentity {
    uint32_t known = 0;
    uint32_t kind = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    unsigned char uuid[16] = {};
    unsigned char luid[8] = {};
    uint32_t pci_domain = 0;
    uint32_t pci_bus = 0;
    uint32_t pci_device = 0;
    uint32_t pci_function = 0;
};

struct DeviceFacts {
    std::string name;
    Memory memory;
    DeviceIdentity identity;
};

// Throws Failed only.
uint32_t CountDevices();
DeviceFacts DescribeDevice(uint32_t device);

// Gets a device ready to compute, and tells what it asks of a graph.
GraphRules OpenDevice(uint32_t device);

// Threads of the processor that compute, when `asked` is what the caller chose (0: nothing).
uint32_t ThreadsFor(uint32_t asked);

// ---- What a graph needs, told before anything is taken ---------------------------

// Why the device cannot compute this node, or hold this table; empty when it can.
std::string WhyNot(uint32_t device, const ggml_tensor* node);

// Adds to the layout of the largest part what the library takes on the side, for this part or a smaller one. Throws Refused
// when a piece of it is larger than the device gives at once.
void FinishLayout(const Settings& settings, ggml_cgraph* graph, Layout& layout);

// Of graphics cards: bytes of the computer's memory that numbers on their way to the card and back take.
uint64_t TransferBytes(const Settings& settings, const Layout& layout, uint64_t score_width, uint64_t largest_weight);

// Throws Failed when the device does not have `bytes`, in words that hold `parts`: what they are made of. Some systems promise
// more than they have, and end the program, or slow it down without end, when it is used.
void CheckMemory(const Settings& settings, uint64_t bytes, const std::string& parts);

// ---- A runtime's share of a device -------------------------------------------------

class Hardware {
public:
    // What it takes is counted in `count`, which must outlive it. Throws Failed.
    Hardware(const Settings& settings, MemoryCount& count);
    ~Hardware();
    Hardware(const Hardware&) = delete;
    Hardware& operator=(const Hardware&) = delete;

    // Takes memory for tables that stay and points each into it. Gives the bytes taken. Throws Failed, with `what`.
    uint64_t Hold(const std::vector<ggml_tensor*>& tables, const char* what, Fresh fresh);
    // Takes the memory the parts are computed in.
    void HoldParts(const Layout& layout, uint64_t score_width);

    // What a graph is bound to, and where its inputs are written.
    const Ground& PartsGround() const;
    InputWindow Inputs() const;

    // All of a held table's numbers.
    void Write(ggml_tensor* table, const void* numbers);
    // Zeros for the bytes from `offset` on.
    void Zero(ggml_tensor* table, size_t offset, size_t bytes);
    // Zeros for all tables that were held as zeros, where that takes less time than one table after the other. False: nothing was done.
    bool ZeroAll();

    // Called once for a graph newly bound.
    void Prepare(ggml_cgraph* graph);
    // Sends the first `input_bytes` of the inputs, computes the graph and waits for it. `scores`, unless null, can be read from Scores() then.
    ggml_status Compute(ggml_cgraph* graph, size_t input_bytes, const ggml_tensor* scores);
    const float* Scores() const;

    // Held to compute the parts, in the device's memory and in the computer's beside it.
    uint64_t WorkingBytes() const;
    uint64_t ComputerBytes() const;
    // "4 threads", or the card's name: for the log.
    std::string Words() const;

private:
    struct Parts;
    std::unique_ptr<Parts> parts_;
};

}  // namespace cyxwiz::text_runtime
