#pragma once

// Where a run keeps its optimizer's state: on the compute device, or in the
// host's memory between updates when the run would not fit otherwise
// (Optimizer::SetStateInHostMemory). The second saves the device the state's
// bytes and costs the time of moving them there and back every step, so it is
// taken only when it is needed.

#include <cstdint>
#include <optional>
#include <string>

namespace cyxwiz {

struct ModelMemoryEstimate;

enum class OptimizerStateChoice {
    Auto,    // on the device where the run fits, else in the host's memory where that helps
    Device,
    Host,
};

// What the place depends on beside the run's memory estimate.
struct OptimizerStateLimits {
    OptimizerStateChoice choice = OptimizerStateChoice::Auto;
    uint64_t memory_cap_bytes = 0;  // the most the run may hold; 0: no limit
    // The device has memory of its own, apart from the host's; empty: not known
    std::optional<bool> device_has_own_memory;
    // What it has free (its whole memory where the driver does not say)
    std::optional<uint64_t> device_bytes;
    std::optional<uint64_t> host_free_bytes;

    // On a device with memory of its own the cap counts that memory alone; on
    // any other, and where it is not known, both sides together.
    bool CountsDeviceAlone() const { return device_has_own_memory.value_or(false); }
};

// The host memory left free beside the state: for the rest of this program and
// of the machine, which would stall on a disk once it swaps.
inline constexpr uint64_t kHostStateMarginBytes = uint64_t{1} << 30;

// The device's free memory that a run's estimate may not count on. The estimate
// counts tensors; the driver also takes memory for compiled kernels, for the math
// libraries and for rounding each allocation up. That is some tens of megabytes
// (more with convolutions), and being short of it ends the run, where keeping the
// state in the host's memory without need only slows it. A cap counts the run's
// own buffers, so it has no such margin.
inline constexpr uint64_t kDeviceMarginBytes = uint64_t{128} << 20;

struct OptimizerStatePlace {
    enum class Where { OnDevice, InHostMemory, DoesNotFit };
    Where where = Where::OnDevice;
    uint64_t needed_bytes = 0;  // the estimate in this place, as the cap counts it
    std::string why;            // plain words
};

// No device calls: the same inputs give the same place. Without a cap a run
// that fits nowhere stays where it is (the estimate can be too high), and it is
// DoesNotFit only over a cap. `estimate` may be empty (not available) where no
// cap and no size of the device's own memory ask for it. Host is taken as asked:
// whether the optimizer can is its own answer.
OptimizerStatePlace ChooseOptimizerStatePlace(const ModelMemoryEstimate& estimate, const OptimizerStateLimits& limits);

// Whole megabytes, as a cap is given (up, so that a figure over the cap reads
// so), and gigabytes for people: two near figures must not read the same.
std::string MemoryText(uint64_t bytes);

}  // namespace cyxwiz
