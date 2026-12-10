#include "rl_common.h"

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/sequential.h>

#include "../training_trace_collector.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <mutex>
#include <set>

namespace cyxwiz::rl {

PolicyRunScopes::PolicyRunScopes(DeviceType device_type, int device_id, ExecutionPolicy policy,
                                 NeuralDispatchObserver observer)
    : target_(NeuralDeviceTarget{device_type, device_id}),
      observer_(observer),
      failure_policy_(IsStrictExecutionPolicy(policy) ? NeuralProviderFailurePolicy::Fail
                                                      : NeuralProviderFailurePolicy::FallBack) {}

namespace {
std::atomic<long long> g_joint_adam_mismatches{0};
}  // namespace

void NoteJointAdamStep(const char* learner, size_t actual, size_t planned) {
    if (actual == planned) return;
    ++g_joint_adam_mismatches;
    static std::mutex mutex;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lock(mutex);
    if (!said.insert(learner ? learner : "").second) return;
    spdlog::warn("{}: its joint Adam step has {} tensors and the placement plan counts {} (joint_adam_steps.h): "
                 "the plan may accept a step the provider declines, or the reverse",
                 learner ? learner : "learner", actual, planned);
}

long long JointAdamStepMismatchesForTesting() { return g_joint_adam_mismatches.load(); }

NetworkRoute FusedNetworkRoute(const FusedMlp& fused) {
    NetworkRoute route;
    route.provider_id = fused.ProviderId();
    route.text = "fused small-network kernels (" + route.provider_id + ")";
    return route;
}

NetworkRoute ArrayFireNetworkRoute(const FusedMlp::Refusal& refusal, const std::string& which) {
    NetworkRoute route;
    route.reason = refusal.reason;
    // A missing provider is the same for every network; another reason is one network's own
    route.detail = refusal.no_provider || which.empty() ? refusal.text : which + ": " + refusal.text;
    if (refusal.no_provider && refusal.absence.fixable) route.missing_provider = refusal.absence.Sentence();
    // Refused before any provider was asked (no reason code): the network itself is not a fusable chain
    route.not_a_chain = !refusal.no_provider && refusal.reason.empty();
    route.text = route.detail.empty() ? std::string("ArrayFire operations") : "ArrayFire operations (" + route.detail + ")";
    return route;
}

PlannedNetworks PlanNetworks(const LearnerNetworks& learner, const std::vector<IExecutableModel*>& models) {
    PlannedNetworks planned;
    std::vector<SequentialModel*> sequential;
    for (size_t i = 0; i < models.size(); ++i) {
        SequentialModel* s = models[i] ? models[i]->AsSequentialModel() : nullptr;
        if (!s) {
            FusedMlp::Refusal refusal;
            refusal.text = "not a sequential network";
            planned.route = ArrayFireNetworkRoute(refusal, NetworksNamed(learner, {i}));
            return planned;
        }
        sequential.push_back(s);
    }
    FusedMlp::Planned plan = FusedMlp::PlanFor(sequential, learner.calls, learner.one_by_one);
    if (plan.networks.empty()) {
        planned.route = ArrayFireNetworkRoute(plan.plan.refusal, NetworksNamed(learner, plan.plan.refused));
        return planned;
    }
    planned.one_by_one = plan.plan.launch == FusedMlp::Plan::Launch::OneByOne;
    planned.route = FusedNetworkRoute(*plan.networks.front());
    planned.fused = std::move(plan.networks);
    return planned;
}

namespace {
constexpr const char* kLatchedWords = "turned off for this run after a provider failure";
}  // namespace

NetworkRoute FailedNetworkRoute(const std::exception& e) {
    NetworkRoute route;
    route.reason = BackendFallbackReasonName(BackendFallbackReason::ProviderLatched);
    route.detail = std::string("the fused kernels failed: ") + e.what() + "; " + kLatchedWords;
    route.text = "ArrayFire operations (" + route.detail + ")";
    return route;
}

void MarkProviderLatched(ComputePathPart& part) {
    const std::string failure =
        part.reason.empty() ? part.detail : part.reason + (part.detail.empty() ? std::string() : ": " + part.detail);
    part.provider_id.clear();  // ArrayFire from then on, whatever ran before
    part.mixed = false;
    part.reason = BackendFallbackReasonName(BackendFallbackReason::ProviderLatched);
    part.detail = (failure.empty() ? std::string() : failure + "; ") + kLatchedWords;
}

ComputePathPart NetworksPart(const NetworkRoute& route) {
    ComputePathPart part;
    part.what = "networks";
    part.family = GpuOperationFamilyName(route.not_a_chain ? GpuOperationFamily::DenseMatmul
                                                           : GpuOperationFamily::FusedMlp);
    part.provider_id = route.provider_id;
    part.reason = route.reason;
    part.detail = route.detail;
    part.arrayfire = "ArrayFire operations";
    return part;
}

ComputePathPart NetworksPart(const NetworkRoute& route, const NeuralDispatchTally& tally, DeviceType device) {
    ComputePathPart part = NetworksPart(route);
    for (const NeuralOp op : {NeuralOp::MlpForward, NeuralOp::MlpBackward}) {
        const NeuralDispatchTally::Entry* entry = tally.Find("fused MLP", op, device);
        if (!entry) continue;
        part.ran += entry->ran;
        part.declined += entry->declined;
        part.failed += entry->failed;
        part.not_served += entry->not_served;
    }
    // On the fused kernels, with calls a provider declined, failed or did not serve
    part.mixed = !part.provider_id.empty() && part.declined + part.failed + part.not_served > 0;
    return part;
}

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

namespace {

// Where a part runs, in words; its reason left out when the networks gave the same one
std::string Where(const ComputePathPart& part, const NetworkRoute& route) {
    const bool said = part.detail.empty() || part.detail == route.detail || part.detail == route.missing_provider;
    const std::string why = said ? std::string() : " (" + part.detail + ")";
    if (part.provider_id.empty()) return part.arrayfire + why;
    return part.mixed ? part.provider_id + ", some calls on ArrayFire" + why : part.provider_id;
}

}  // namespace

std::string FormatComputePath(const NetworkRoute& route, const std::vector<ComputePathPart>& ops) {
    std::string text = route.text;
    for (size_t i = 0; i < ops.size();) {
        // Neighbours that run the same way share one entry
        const std::string where = Where(ops[i], route);
        std::string names = ops[i].what;
        size_t j = i + 1;
        for (; j < ops.size() && Where(ops[j], route) == where; ++j) names += ", " + ops[j].what;
        text += "; " + names + ": " + where;
        i = j;
    }
    return text;
}

std::vector<ComputePathPart> ComputePathParts(const NetworkRoute& route, const std::vector<ComputePathPart>& ops,
                                              const NeuralDispatchTally& tally, DeviceType device) {
    std::vector<ComputePathPart> parts{NetworksPart(route, tally, device)};
    parts.insert(parts.end(), ops.begin(), ops.end());
    return parts;
}

void RethrowProviderRouteError(const std::exception& e) {
    if (IsNeuralProviderRouteError(e)) throw;  // the exception being handled
}

}  // namespace cyxwiz::rl
