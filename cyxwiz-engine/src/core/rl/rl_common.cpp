#include "rl_common.h"

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/sequential.h>

#include "../training_trace_collector.h"

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <bit>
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

float NonFiniteCount(const std::vector<Tensor>& tensors) {
    af::array count = af::constant(0.0f, 1);
    for (const Tensor& t : tensors) {
        if (t.NumElements() == 0) continue;
        const af::array a = af::flat(t.GetSemanticArray());
        count = count + af::count(af::isNaN(a) || af::isInf(a)).as(f32);
    }
    return Tensor::FromSemanticArray(count, {1}).ReadData<float>()[0];
}

size_t FirstNonFinite(const float* values, size_t count) {
    // NaN and the infinities are the values whose exponent bits are all set.
    // The first pass has no branch, so the compiler makes it one of wide
    // integer steps; only when it finds one is the first looked for.
    constexpr uint32_t kExponent = 0x7F800000u;
    uint32_t found = 0;
    for (size_t i = 0; i < count; ++i)
        found |= static_cast<uint32_t>((std::bit_cast<uint32_t>(values[i]) & kExponent) == kExponent);
    if (found == 0) return count;
    for (size_t i = 0; i < count; ++i)
        if ((std::bit_cast<uint32_t>(values[i]) & kExponent) == kExponent) return i;
    return count;
}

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
    // Above the fused networks' size limit on the device: ArrayFire, by
    // design, before any provider is asked (Compile's forecast asks the same)
    if (const FusedWorkLimit limit =
            FusedWorkLimitFor(CaptureCurrentNeuralDeviceTarget(), FusedWorkConsumer::RlNetworks);
        limit.work > 0) {
        std::vector<NeuralOpRequest> chains;
        for (SequentialModel* s : sequential) {
            std::string why;
            NeuralOpRequest chain;
            if (!FusedMlp::DescribeChain(*s, 0, s->Size(), chain, why)) break;  // PlanFor says why
            chains.push_back(chain);
        }
        FusedMlp::Plan above;
        if (chains.size() == sequential.size() && AboveFusedNetworkLimit(learner, chains, limit, above)) {
            planned.route = ArrayFireNetworkRoute(above.refusal, NetworksNamed(learner, above.refused));
            return planned;
        }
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

NetworkRoute FailedNetworkRoute(const std::exception& e) {
    NetworkRoute route;
    route.reason = BackendFallbackReasonName(BackendFallbackReason::ProviderLatched);
    route.detail = std::string("the fused kernels failed: ") + e.what() + "; " + kProviderLatchedWords;
    route.text = "ArrayFire operations (" + route.detail + ")";
    return route;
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
