// Where a run keeps its optimizer's state (ChooseOptimizerStatePlace), on made-up
// devices: every outcome, and both sides of each limit, one byte apart.
#include "../src/core/model_memory_estimate.h"
#include "../src/core/optimizer_state_place.h"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

using namespace cyxwiz;
using Where = OptimizerStatePlace::Where;

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;

int failures = 0;

// 510 MiB as it is; 410 on the device and 210 in the host's memory with the
// state there.
ModelMemoryEstimate Estimate() {
    ModelMemoryEstimate estimate;
    estimate.available = true;
    estimate.parameter_bytes = 100 * kMiB;
    estimate.gradient_bytes = 100 * kMiB;
    estimate.optimizer_bytes = 200 * kMiB;
    estimate.activation_bytes = 50 * kMiB;
    estimate.backward_bytes = 60 * kMiB;
    estimate.optimizer_step_bytes = 40 * kMiB;
    estimate.total_bytes = 510 * kMiB;
    estimate.checkpoint_bytes = 2 * 20 * kMiB;
    estimate.host_state_bytes = 190 * kMiB;
    estimate.host_state_step_bytes = 150 * kMiB;
    return estimate;
}

constexpr uint64_t kAsItIs = 510 * kMiB, kMoved = 410 * kMiB, kInHost = 210 * kMiB;

// A GPU with memory of its own, a cap, and room for the state in the host's memory.
// `device` is what it has free, the margin in it.
OptimizerStateLimits Gpu(uint64_t cap, std::optional<uint64_t> device = std::nullopt) {
    OptimizerStateLimits limits;
    limits.memory_cap_bytes = cap;
    limits.device_has_own_memory = true;
    limits.device_bytes = device;
    limits.host_free_bytes = kInHost + kHostStateMarginBytes;
    return limits;
}

void Expect(const std::string& what, const ModelMemoryEstimate& estimate, const OptimizerStateLimits& limits, Where where,
            uint64_t needed, const std::string& why) {
    static const char* const names[] = {"on the device", "in the host's memory", "does not fit"};
    const OptimizerStatePlace place = ChooseOptimizerStatePlace(estimate, limits);
    if (place.where == where && place.needed_bytes == needed && place.why.find(why) != std::string::npos) return;
    ++failures;
    std::cout << "FAIL: " << what << ": " << names[static_cast<int>(place.where)] << ", " << place.needed_bytes << " bytes, \""
              << place.why << "\"; expected " << names[static_cast<int>(where)] << ", " << needed << " bytes, \"" << why << "\"\n";
}

}  // namespace

int main() {
    const ModelMemoryEstimate estimate = Estimate();

    // The cap of a GPU with memory of its own
    Expect("it fits to the byte", estimate, Gpu(kAsItIs), Where::OnDevice, kAsItIs, "fits");
    Expect("a byte short", estimate, Gpu(kAsItIs - 1), Where::InHostMemory, kMoved, "510 MB");
    Expect("the rest fits to the byte", estimate, Gpu(kMoved), Where::InHostMemory, kMoved, "has 410 MB");
    Expect("the rest is a byte over", estimate, Gpu(kMoved - 1), Where::DoesNotFit, kAsItIs, "still need about 410 MB");

    // The host's memory: the state, a tensor of a checkpoint and the margin
    auto limits = Gpu(kAsItIs - 1);
    limits.host_free_bytes = kInHost + kHostStateMarginBytes - 1;
    Expect("the host's memory is a byte short", estimate, limits, Where::DoesNotFit, kAsItIs, "free there");
    limits.host_free_bytes.reset();
    Expect("the host's free memory is not known", estimate, limits, Where::DoesNotFit, kAsItIs, "not known");
    limits.memory_cap_bytes = kAsItIs;
    Expect("it is not asked for when the run fits", estimate, limits, Where::OnDevice, kAsItIs, "fits");

    // An optimizer that cannot, or has nothing large enough to move
    auto unsupported = estimate;
    unsupported.no_host_state = "SGD cannot";
    unsupported.host_state_bytes = unsupported.host_state_step_bytes = 0;
    Expect("the optimizer cannot", unsupported, Gpu(kAsItIs - 1), Where::DoesNotFit, kAsItIs, "SGD cannot");
    Expect("nor need it", unsupported, Gpu(kAsItIs), Where::OnDevice, kAsItIs, "fits");
    auto tiny = estimate;
    tiny.host_state_bytes = 0;
    Expect("nothing large enough", tiny, Gpu(kAsItIs - 1), Where::DoesNotFit, kAsItIs, "large enough");

    // No cap: the device's own memory, less a margin, chooses and never refuses
    constexpr uint64_t kMargin = kDeviceMarginBytes;
    Expect("the device holds it and the margin", estimate, Gpu(0, kAsItIs + kMargin), Where::OnDevice, kAsItIs, "fits");
    Expect("a byte of the margin is missing", estimate, Gpu(0, kAsItIs + kMargin - 1), Where::InHostMemory, kMoved,
           "has 510 MB beside a margin of");
    Expect("the device is short either way", estimate, Gpu(0, kMoved + kMargin - 1), Where::InHostMemory, kMoved, "510 MB");
    Expect("the device has less than the margin", estimate, Gpu(0, kMargin - 1), Where::InHostMemory, kMoved, "has 0 KB");
    Expect("less than the margin, and the optimizer cannot", unsupported, Gpu(0, kMargin - 1), Where::OnDevice, kAsItIs, "SGD cannot");
    Expect("short, and the optimizer cannot", unsupported, Gpu(0, kMoved), Where::OnDevice, kAsItIs, "SGD cannot");
    limits = Gpu(0, kMoved);
    limits.host_free_bytes = kInHost;
    Expect("short, and so is the host's memory", estimate, limits, Where::OnDevice, kAsItIs, "free there");
    Expect("a device of unknown size", estimate, Gpu(0), Where::OnDevice, kAsItIs, "not known");

    // A cap above what the device has: the smaller of the two chooses, the cap
    // refuses. The margin is the device's: a cap is used to the byte.
    Expect("the cap is over the device's memory", estimate, Gpu(600 * kMiB, 500 * kMiB + kMargin), Where::InHostMemory, kMoved,
           "has 500 MB beside a margin of");
    Expect("the device's memory is over the cap", estimate, Gpu(500 * kMiB, 600 * kMiB + kMargin), Where::InHostMemory, kMoved,
           "has 500 MB");
    Expect("a cap the run fits to the byte", estimate, Gpu(kAsItIs, kAsItIs + kMargin), Where::OnDevice, kAsItIs, "fits");
    Expect("the same cap, and a byte of the margin is missing", estimate, Gpu(kAsItIs, kAsItIs + kMargin - 1), Where::InHostMemory,
           kMoved, "beside a margin of");
    Expect("the optimizer cannot, under the cap", unsupported, Gpu(600 * kMiB, 500 * kMiB), Where::OnDevice, kAsItIs, "SGD cannot");

    // A device in the host's memory, or one nobody knows: both sides count
    // together, and moving the state between them frees nothing
    for (const std::optional<bool> own : {std::optional<bool>(false), std::optional<bool>()}) {
        const std::string device = own ? "a device in the host's memory" : "a device of an unknown kind";
        const std::string why = own ? "uses the host's memory" : "not known";
        limits = Gpu(kAsItIs, 100 * kMiB);
        limits.device_has_own_memory = own;
        Expect(device + ", at the cap", estimate, limits, Where::OnDevice, kAsItIs, why);
        limits.memory_cap_bytes = kAsItIs - 1;
        Expect(device + ", over it", estimate, limits, Where::DoesNotFit, kAsItIs, why);
        limits.memory_cap_bytes = 0;
        Expect(device + ", without one", estimate, limits, Where::OnDevice, kAsItIs, why);
        // A checkpoint's tensor is there twice, once on each side
        auto wide = estimate;
        wide.checkpoint_bytes = 2 * 70 * kMiB;
        limits.memory_cap_bytes = kAsItIs;
        Expect(device + ", a checkpoint over it", wide, limits, Where::DoesNotFit, 590 * kMiB, why);
    }
    auto wide = estimate;
    wide.checkpoint_bytes = 2 * 70 * kMiB;
    Expect("a checkpoint on a GPU takes one on the device", wide, Gpu(520 * kMiB), Where::OnDevice, 520 * kMiB, "fits");

    // Asked for: taken where the cap allows it
    limits = Gpu(0);
    limits.choice = OptimizerStateChoice::Device;
    Expect("the device, asked for", estimate, limits, Where::OnDevice, kAsItIs, "asked");
    limits.memory_cap_bytes = kAsItIs - 1;
    Expect("the device, asked for, over the cap", estimate, limits, Where::DoesNotFit, kAsItIs, "asked");
    limits = Gpu(kMoved, kAsItIs);
    limits.choice = OptimizerStateChoice::Host;
    Expect("the host's memory, asked for", estimate, limits, Where::InHostMemory, kMoved, "asked");
    limits.memory_cap_bytes = kMoved - 1;
    Expect("the host's memory, asked for, over the cap", estimate, limits, Where::DoesNotFit, kMoved, "asked");
    limits.device_has_own_memory = false;
    limits.memory_cap_bytes = kMoved + kInHost;
    Expect("asked for in one memory", estimate, limits, Where::InHostMemory, kMoved + kInHost, "asked");
    limits.memory_cap_bytes = kMoved + kInHost - 1;
    Expect("asked for in one memory, over the cap", estimate, limits, Where::DoesNotFit, kMoved + kInHost, "asked");
    limits.memory_cap_bytes = 0;
    Expect("asked for, nothing estimated", {}, limits, Where::InHostMemory, 0, "asked");

    std::cout << (failures ? "FAILED: " + std::to_string(failures) : std::string("The optimizer state's place passed")) << "\n";
    return failures ? 1 : 0;
}
