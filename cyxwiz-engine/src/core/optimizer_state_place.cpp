#include "optimizer_state_place.h"

#include "data_budget.h"
#include "model_memory_estimate.h"

#include <algorithm>
#include <utility>

namespace cyxwiz {

namespace {

// Why the state cannot go to the host's memory, or that it would not help
// enough; empty when it can go.
std::string HostRefusal(const ModelMemoryEstimate& estimate, const OptimizerStateLimits& limits, uint64_t needed) {
    if (!estimate.no_host_state.empty()) return estimate.no_host_state;
    if (estimate.host_state_bytes == 0) return "no part of the optimizer's state is large enough to keep in the host's memory";
    if (!limits.host_free_bytes) return "how much of the host's memory is free is not known";
    const uint64_t host = estimate.HostPeakBytes() + kHostStateMarginBytes;
    if (host > *limits.host_free_bytes) {
        return "the optimizer's state in the host's memory needs " + MemoryText(host) + " free there, a margin counted, and " +
               MemoryText(*limits.host_free_bytes) + " is";
    }
    if (limits.memory_cap_bytes > 0 && needed > limits.memory_cap_bytes) {
        return "with the optimizer's state in the host's memory it would still need about " + MemoryText(needed);
    }
    return {};
}

}  // namespace

OptimizerStatePlace ChooseOptimizerStatePlace(const ModelMemoryEstimate& estimate, const OptimizerStateLimits& limits) {
    using Where = OptimizerStatePlace::Where;
    const bool device_alone = limits.CountsDeviceAlone();
    const uint64_t on_device = device_alone ? estimate.DevicePeakBytes(false) : estimate.PeakWithCheckpointBytes();
    const uint64_t in_host =
        estimate.DevicePeakBytes(true) + (device_alone ? 0 : estimate.HostPeakBytes());
    const auto placed = [&limits](Where where, uint64_t needed, std::string why) {
        const bool over = limits.memory_cap_bytes > 0 && needed > limits.memory_cap_bytes;
        return OptimizerStatePlace{over ? Where::DoesNotFit : where, needed, std::move(why)};
    };

    if (limits.choice == OptimizerStateChoice::Device) return placed(Where::OnDevice, on_device, "asked for");
    if (limits.choice == OptimizerStateChoice::Host) return placed(Where::InHostMemory, in_host, "asked for");
    if (!limits.device_has_own_memory) {
        return placed(Where::OnDevice, on_device, "whether the device has memory of its own is not known");
    }
    if (!device_alone) return placed(Where::OnDevice, on_device, "the device uses the host's memory");

    std::optional<uint64_t> room = limits.device_bytes;
    if (room) *room -= (std::min)(*room, kDeviceMarginBytes);
    const bool capped = limits.memory_cap_bytes > 0 && limits.memory_cap_bytes <= room.value_or(limits.memory_cap_bytes);
    if (capped) room = limits.memory_cap_bytes;
    if (!room) return placed(Where::OnDevice, on_device, "how much memory the device has is not known");
    if (on_device <= *room) return placed(Where::OnDevice, on_device, "it fits there");

    const std::string refusal = HostRefusal(estimate, limits, in_host);
    if (!refusal.empty()) return placed(Where::OnDevice, on_device, refusal);
    return placed(Where::InHostMemory, in_host,
                  "with it on the device the run needs about " + MemoryText(on_device) + " there, and it has " + MemoryText(*room) +
                      (capped ? "" : " beside a margin of " + MemoryText(kDeviceMarginBytes)));
}

std::string MemoryText(uint64_t bytes) {
    constexpr uint64_t kMb = 1ull << 20;
    if (bytes < kMb) return std::to_string((bytes + 1023) / 1024) + " KB";
    const std::string text = std::to_string((bytes + kMb - 1) / kMb) + " MB";
    return bytes < 1024 * kMb ? text : text + " (" + FormatDataBytes(bytes) + ")";
}

}  // namespace cyxwiz
