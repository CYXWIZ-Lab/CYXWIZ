#include "compute_path_part.h"

#include <cyxwiz/backend_fallback_reason.h>
#include <cyxwiz/gpu_execution_modes.h>

namespace cyxwiz {

ComputePathPart DispatchedPart(const char* what, const NeuralDispatchTally& tally, const char* layer, NeuralOp op,
                               DeviceType device, const std::string& unasked) {
    ComputePathPart part;
    part.what = what;
    if (const auto family = NeuralOpFamily(op)) part.family = GpuOperationFamilyName(*family);
    const NeuralDispatchTally::Entry* entry = tally.Find(layer, op, device);
    if (!entry) {
        part.detail = unasked;
        return part;
    }
    part.ran = entry->ran;
    part.declined = entry->declined;
    part.failed = entry->failed;
    part.not_served = entry->not_served;
    const uint64_t elsewhere = entry->declined + entry->failed + entry->not_served;
    if (entry->ran > 0) {
        part.provider_id = entry->provider_id;
        part.mixed = elsewhere > 0;
    }
    if (elsewhere > 0) {
        part.reason = entry->reason;
        part.detail = entry->detail.empty() ? entry->reason : entry->detail;
    }
    return part;
}

void MarkProviderLatched(ComputePathPart& part) {
    const std::string failure =
        part.reason.empty() ? part.detail : part.reason + (part.detail.empty() ? std::string() : ": " + part.detail);
    part.provider_id.clear();  // ArrayFire from then on, whatever ran before
    part.mixed = false;
    part.reason = BackendFallbackReasonName(BackendFallbackReason::ProviderLatched);
    part.detail = (failure.empty() ? std::string() : failure + "; ") + kProviderLatchedWords;
}

std::optional<ComputePathPart> AdamPart(const NeuralDispatchTally& tally, DeviceType device, const AdamRoute& adam) {
    if (adam.together && !tally.Find("Adam", NeuralOp::AdamStep, device)) return std::nullopt;
    ComputePathPart part = DispatchedPart("Adam", tally, "Adam", NeuralOp::AdamStep, device, adam.why);
    part.arrayfire = "ArrayFire, per tensor";
    if (!adam.together) {  // per tensor from now on, whatever ran before
        const NeuralDispatchTally::Entry* entry = tally.Find("Adam", NeuralOp::AdamStep, device);
        if (entry && entry->failed > 0) {
            MarkProviderLatched(part);
        } else {
            part.provider_id.clear();
            part.mixed = false;
            if (part.detail.empty()) part.detail = adam.why;
        }
    }
    return part;
}

std::optional<ComputePathPart> GraphAdamPart(const NeuralDispatchTally& tally, DeviceType device,
                                             const AdamRoute& adam) {
    std::optional<ComputePathPart> part = AdamPart(tally, device, adam);
    if (part && !adam.together && !tally.Find("Adam", NeuralOp::AdamStep, device)) {
        part->idle = true;
        part->detail = "the joint step does not take this model's step (" + adam.why +
                       "): each parameter tensor steps on ArrayFire";
    }
    return part;
}

}  // namespace cyxwiz
