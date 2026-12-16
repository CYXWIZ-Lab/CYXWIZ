// The RL provider calls go through the one provider dispatch (TOFIX233 B):
// the fused small-network kernels (FusedMlp), the joint Adam step
// (AdamOptimizer::StepTogether) and PPO's kernels (sampling, GAE) report each
// call to the run's dispatch observer and follow its failure policy, as the
// graph layers do (TOFIX232).
//
// A learner's networks are planned once for the run from every call it will
// send (FusedMlp::PlanFor, rl/learner_networks.h): with the stub's size limit,
// the plan is both networks in one launch, one by one, or ArrayFire with the
// stub's own reason, and Compile's forecast (FusedMlp::PlanChains) agrees.
//
// On the CPU route a stub provider stands in for a GPU provider. Its calls
// fail (the CPU route has no device-resident queue), which is the case under
// test: with FallBack the call reports Failed and the caller runs its
// ArrayFire path; with Fail (a Strict run) it stops with
// NeuralProviderRouteError. On a GPU route whose provider runs the fused MLP,
// a forward is reported as Ran.

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/rl/ppo.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include "../src/core/rl/learner_networks.h"
#include "oracle/oracle_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

constexpr const char* kStub = "cyxwiz.test-rl-stub";

// Serves every RL op on the CPU route; declines a fused forward of 5 rows,
// and a small-network call above its size limit when one is set
constexpr size_t kDeclinedRows = 5;
constexpr const char* kDeclineReason = "the stub takes no 5-row forward";
size_t g_work_limit = 0;  // rows x weights; 0: none

// Rows x the sum over the request's networks and layers of inputs x units
size_t Work(const cyxwiz::NeuralOpRequest& r) {
    size_t weights = 0;
    for (size_t l = 0; l < r.mlp_layers; ++l) weights += r.mlp_widths[l] * r.mlp_widths[l + 1];
    if (r.mlp_networks == 2)
        for (size_t l = 0; l < r.mlp2_layers; ++l) weights += r.mlp2_widths[l] * r.mlp2_widths[l + 1];
    return r.batch * weights;
}

class StubRlProvider final : public cyxwiz::INeuralNetworkProvider {
public:
    const char* ProviderId() const override { return kStub; }
    cyxwiz::DeviceType Platform() const override { return cyxwiz::DeviceType::CPU; }
    std::string Version() const override { return std::string(kStub) + " 0.0.1"; }
    cyxwiz::NeuralCapability QueryCapability(const cyxwiz::NeuralOpRequest& request) const override {
        cyxwiz::NeuralCapability capability;
        if (request.op == cyxwiz::NeuralOp::MlpForward && request.batch == kDeclinedRows) {
            capability.detail = kDeclineReason;
            return capability;
        }
        const bool mlp = request.op == cyxwiz::NeuralOp::MlpForward || request.op == cyxwiz::NeuralOp::MlpBackward;
        if (mlp && g_work_limit > 0 && Work(request) > g_work_limit) {
            capability.reason = cyxwiz::BackendFallbackReason::OpenclProviderAboveRetentionCeiling;
            capability.detail = "the stub takes up to " + std::to_string(g_work_limit) + " rows x weights";
            return capability;
        }
        switch (request.op) {
            case cyxwiz::NeuralOp::MlpForward:
            case cyxwiz::NeuralOp::MlpBackward:
            case cyxwiz::NeuralOp::AdamStep:
            case cyxwiz::NeuralOp::PpoSample:
            case cyxwiz::NeuralOp::PpoLoss:
            case cyxwiz::NeuralOp::PpoGae:
                capability.supported = true;
                break;
            default:
                capability.detail = "the stub serves the RL ops";
        }
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(const cyxwiz::NeuralOpRequest&) const override { return {}; }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest&, cyxwiz::NeuralOpBuffers&) override {
        cyxwiz::NeuralOpStatus status;
        status.detail = "the stub runs nothing on the host";
        return status;
    }
};

std::vector<cyxwiz::NeuralDispatchEvent> events;
void Collect(const cyxwiz::NeuralDispatchEvent& event) { events.push_back(event); }

bool OneEvent(const std::string& layer, const std::string& op, cyxwiz::NeuralDispatchOutcome outcome,
              const std::string& provider) {
    return events.size() == 1 && events[0].layer == layer && events[0].op == op && events[0].outcome == outcome &&
           events[0].provider_id == provider;
}

std::string Describe() {
    std::string out = std::to_string(events.size()) + " event(s)";
    for (const auto& e : events)
        out += "; " + e.provider_id + " " + e.layer + " " + e.op + " " + cyxwiz::NeuralDispatchOutcomeName(e.outcome);
    return out;
}

cyxwiz::Tensor Filled(const std::vector<size_t>& shape, float start) {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = start + 0.01f * static_cast<float>(i % 17);
    return cyxwiz::Tensor(shape, v.data(), cyxwiz::DataType::Float32);
}

cyxwiz::SequentialModel Network() {
    cyxwiz::SequentialModel m;
    m.Add<cyxwiz::LinearModule>(4, 8, true);
    m.Add<cyxwiz::TanhModule>();
    m.Add<cyxwiz::LinearModule>(8, 2, true);
    return m;
}

enum class Thrown { Nothing, Other, Route };

template <typename F>
Thrown Run(F&& call) {
    try {
        call();
    } catch (const cyxwiz::NeuralProviderRouteError&) {
        return Thrown::Route;
    } catch (const std::exception&) {
        return Thrown::Other;
    }
    return Thrown::Nothing;
}

void CheckFusedMlp() {
    auto model = Network();
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    Check(fused != nullptr, "the stub serves the network (" + why + ")");
    if (!fused) return;
    Check(fused->ProviderId() == kStub, "the fused network names its provider: " + fused->ProviderId());
    const auto x = Filled({3, 4}, 0.1f);

    events.clear();
    Check(Run([&] { fused->Forward(x, true); }) == Thrown::Other,
          "FallBack: the fused forward fails as itself, so the trainer runs the layers");
    Check(OneEvent("fused MLP", "mlp_forward", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "FallBack: the fused forward reports Failed: " + Describe());

    events.clear();
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        Check(Run([&] { fused->Forward(x, false); }) == Thrown::Route,
              "Fail: the fused forward stops with the provider route error");
    }
    Check(OneEvent("fused MLP", "mlp_forward", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "Fail: the fused forward reports Failed: " + Describe());

    // A declined call: the trainer's message carries the provider's reason
    events.clear();
    std::string declined;
    try {
        fused->Forward(Filled({kDeclinedRows, 4}, 0.1f), false);
    } catch (const std::exception& e) {
        declined = e.what();
    }
    Check(declined.find(kStub) != std::string::npos && declined.find(kDeclineReason) != std::string::npos,
          "a declined fused forward names the provider and its reason: " + declined);
    Check(OneEvent("fused MLP", "mlp_forward", cyxwiz::NeuralDispatchOutcome::Declined, kStub),
          "a declined fused forward reports Declined: " + Describe());

    // Two networks in one launch
    auto other = Network();
    auto fused_other = cyxwiz::FusedMlp::For(other, why);
    Check(fused_other != nullptr, "the stub serves the second network (" + why + ")");
    if (!fused_other) return;
    events.clear();
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        Check(Run([&] { cyxwiz::FusedMlp::ForwardPair(*fused, *fused_other, x, true); }) == Thrown::Route,
              "Fail: the paired forward stops with the provider route error");
    }
    Check(OneEvent("fused MLP", "mlp_forward", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "Fail: the paired forward reports Failed: " + Describe());
}

void CheckAdam() {
    std::map<std::string, cyxwiz::Tensor> parameters{{"w", Filled({3, 2}, 0.5f)}};
    std::map<std::string, cyxwiz::Tensor> gradients{{"w", Filled({3, 2}, -0.2f)}};
    cyxwiz::AdamOptimizer optimizer(0.01);
    const std::vector<cyxwiz::AdamOptimizer::Group> groups{{&optimizer, &parameters, &gradients}};

    events.clear();
    std::string why;
    bool together = true;
    Check(Run([&] { together = cyxwiz::AdamOptimizer::StepTogether(groups, 0.0f, why); }) == Thrown::Nothing,
          "FallBack: the joint Adam step does not throw");
    Check(!together && why.find(kStub) != std::string::npos,
          "FallBack: the joint Adam step says the provider failed, so each optimizer steps: " + why);
    Check(OneEvent("Adam", "adam_step", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "FallBack: the joint Adam step reports Failed: " + Describe());

    events.clear();
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        Check(Run([&] { cyxwiz::AdamOptimizer::StepTogether(groups, 0.0f, why); }) == Thrown::Route,
              "Fail: the joint Adam step stops with the provider route error");
    }
    Check(OneEvent("Adam", "adam_step", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "Fail: the joint Adam step reports Failed: " + Describe());
}

double MaxDifference(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
    if (a.Shape() != b.Shape()) return 1e30;
    const float* x = a.ReadData<float>();
    const float* y = b.ReadData<float>();
    double d = 0.0;
    for (size_t i = 0; i < a.NumElements(); ++i) d = std::max(d, static_cast<double>(std::fabs(x[i] - y[i])));
    return d;
}

void CheckPpo(const cyxwiz::Tensor& want_advantages, const cyxwiz::Tensor& want_returns) {
    const auto rewards = Filled({5, 2}, 1.0f);
    const auto values = Filled({5, 2}, 0.3f);
    const auto dones = cyxwiz::Tensor::Zeros({5, 2}, cyxwiz::DataType::Float32);
    const auto last = Filled({2}, 0.2f);

    cyxwiz::Tensor advantages, returns;
    const auto gae = [&] { cyxwiz::rl::ComputeGae(rewards, values, dones, last, 0.99f, 0.95f, advantages, returns); };
    {
        // Run 1, FallBack: the ArrayFire GAE, the same as with no provider
        const cyxwiz::rl::ScopedPpoProviderRun first_run;
        events.clear();
        Check(Run(gae) == Thrown::Nothing, "FallBack: GAE does not throw");
        Check(MaxDifference(advantages, want_advantages) < 1e-6 && MaxDifference(returns, want_returns) < 1e-6,
              "FallBack: GAE equals the ArrayFire path");
        Check(OneEvent("PPO", "ppo_gae", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
              "FallBack: GAE reports Failed: " + Describe());
        Check(first_run.IsOff(2) && !first_run.IsOff(0) && !first_run.IsOff(1),
              "the run turns off the op that failed, and only that one");
        // The op stays on ArrayFire for the rest of this run: no provider call again
        events.clear();
        gae();
        gae();
        Check(events.empty(), "after a failure GAE stays on ArrayFire for the rest of the run: " + Describe());
        // ... but not for a Strict run, which asks the provider whatever was
        // met before, and stops at its failure (without setting the latch)
        events.clear();
        {
            const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
            Check(Run(gae) == Thrown::Route, "Fail: GAE after an earlier failure still asks the provider and stops");
        }
        Check(OneEvent("PPO", "ppo_gae", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
              "Fail: GAE after an earlier failure reports Failed: " + Describe());
    }
    {
        // Run 2 in the same process: run 1's failure did not change its path.
        // It asks the provider again (the latch was run 1's, not the process's).
        const cyxwiz::rl::ScopedPpoProviderRun second_run;
        Check(!second_run.IsOff(2), "a new run starts with nothing turned off");
        events.clear();
        Check(Run(gae) == Thrown::Nothing, "run 2: GAE does not throw");
        Check(OneEvent("PPO", "ppo_gae", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
              "run 2 asks the provider again after run 1's failure: " + Describe());
        Check(MaxDifference(advantages, want_advantages) < 1e-6, "run 2: GAE equals the ArrayFire path");
    }
    // Outside any run nothing is remembered: every call asks the provider
    events.clear();
    gae();
    gae();
    Check(events.size() == 2, "outside a run every call asks the provider: " + Describe());

    // Fail: sampling stops with the provider route error
    const auto head = Filled({3, 2}, 0.0f);
    const auto value = Filled({3}, 0.5f);
    events.clear();
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        Check(Run([&] { cyxwiz::rl::PpoSampleStep(head, value, cyxwiz::Tensor(), true, 7); }) == Thrown::Route,
              "Fail: PPO sampling stops with the provider route error");
    }
    Check(OneEvent("PPO", "ppo_sample", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "Fail: PPO sampling reports Failed: " + Describe());
    // A Strict failure sets no latch: a later Compatibility call still asks
    events.clear();
    cyxwiz::rl::PpoSampleStep(head, value, cyxwiz::Tensor(), true, 7);
    Check(OneEvent("PPO", "ppo_sample", cyxwiz::NeuralDispatchOutcome::Failed, kStub),
          "a Strict failure leaves the op on the provider for a later run: " + Describe());
}

// A network's chain as the plan reads it
cyxwiz::NeuralOpRequest ChainRequest(const std::vector<size_t>& widths) {
    cyxwiz::NeuralOpRequest chain;
    chain.mlp_layers = widths.size() - 1;
    for (size_t l = 0; l < widths.size(); ++l) chain.mlp_widths[l] = widths[l];
    chain.mlp_activations[0] = cyxwiz::NeuralActivation::Tanh;
    return chain;
}

// The run's plan, from every call it sends, beside Compile's for the same calls
void CheckPlans() {
    // PPO's policy 4-8-2 (48 weights) and value network 4-8-1 (40): 8 copies,
    // 32 steps, minibatches of 64. Its calls: both forwards at 8 rows (704),
    // the value network's at 8 (320), both forwards kept at 64 (5,632) and both
    // backwards at 64 (5,632); alone at 64, the policy's 3,072, the value's 2,560
    auto policy = Network();
    cyxwiz::SequentialModel value;
    value.Add<cyxwiz::LinearModule>(4, 8, true);
    value.Add<cyxwiz::TanhModule>();
    value.Add<cyxwiz::LinearModule>(8, 1, true);
    const cyxwiz::rl::LearnerNetworks ppo = cyxwiz::rl::PpoNetworkCalls(8, 32, 64);
    Check(ppo.calls.size() == 4 && ppo.one_by_one, "PPO sends four kinds of call and can split its pair");
    const std::vector<cyxwiz::NeuralOpRequest> chains{ChainRequest({4, 8, 2}), ChainRequest({4, 8, 1})};
    const cyxwiz::NeuralDeviceTarget target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    using Launch = cyxwiz::FusedMlp::Plan::Launch;
    const auto plan = [&](size_t limit, const cyxwiz::rl::LearnerNetworks& learner) {
        g_work_limit = limit;
        auto planned = cyxwiz::FusedMlp::PlanFor({&policy, &value}, learner.calls, learner.one_by_one);
        const auto forecast = cyxwiz::FusedMlp::PlanChains(chains, learner.calls, target, learner.one_by_one);
        Check(forecast.launch == planned.plan.launch && forecast.refusal.text == planned.plan.refusal.text &&
                  forecast.refused == planned.plan.refused,
              "Compile's forecast asks the same questions and gets the run's answer (limit " + std::to_string(limit) +
                  "): " + planned.plan.refusal.text + " / " + forecast.refusal.text);
        g_work_limit = 0;
        return planned;
    };

    // Every call taken: both networks in one launch
    auto together = plan(0, ppo);
    Check(together.plan.launch == Launch::Together && together.networks.size() == 2 &&
              together.plan.provider_id == kStub && together.networks[0]->ProviderId() == kStub,
          "every call taken: the pair in one launch, on the stub");

    // The pair's minibatch over the limit, each network's under it: one by one
    auto one_by_one = plan(4000, ppo);
    Check(one_by_one.plan.launch == Launch::OneByOne && one_by_one.networks.size() == 2,
          "the pair declined, each network taken: one by one");

    // A network's own minibatch over it: ArrayFire for both, before the run,
    // with the stub's reason and the network it is about; the rollout's calls
    // (under the limit) do not split the plan
    events.clear();
    auto declined = plan(2000, ppo);
    const std::string which = cyxwiz::rl::NetworksNamed(ppo, declined.plan.refused);
    const std::string words = which + ": " + declined.plan.refusal.text;
    Check(declined.plan.launch == Launch::ArrayFire && declined.networks.empty(),
          "a network's minibatch declined: ArrayFire for the run");
    Check(words == std::string("policy network: ") + kStub + " declined this network: the stub takes up to 2000 rows x weights",
          "in the declined wording, naming the network and the stub's reason: " + words);
    Check(declined.plan.refusal.reason == "opencl_provider_above_retention_ceiling" && !declined.plan.refusal.no_provider,
          "with the stub's reason code: " + declined.plan.refusal.reason);
    Check(declined.plan.declined.op == cyxwiz::NeuralOp::MlpForward && declined.plan.declined.batch == 64 &&
              declined.plan.declined.training,
          "the declined call is the minibatch's kept forward, at its 64 rows");
    bool told = false;
    for (const auto& e : events)
        told |= e.layer == "fused MLP" && e.outcome == cyxwiz::NeuralDispatchOutcome::Declined;
    Check(told, "the run's observer is told of the declined call: " + Describe());

    // A learner that cannot split its pairs (SAC, TD3): the pair declined is
    // ArrayFire, naming both networks
    cyxwiz::rl::LearnerNetworks pairs_only = ppo;
    pairs_only.one_by_one = false;
    auto whole = plan(4000, pairs_only);
    const std::string both = cyxwiz::rl::NetworksNamed(pairs_only, whole.plan.refused);
    Check(whole.plan.launch == Launch::ArrayFire &&
              both + ": " + whole.plan.refusal.text ==
                  std::string("policy network and value network: ") + kStub +
                      " declined these networks in one launch: the stub takes up to 4000 rows x weights",
          "a learner that sends its pairs whole: ArrayFire, both named: " + both + ": " + whole.plan.refusal.text);

    // Rows are a maximum: a short last minibatch of a taken plan is taken too
    g_work_limit = 5632;
    auto at_limit = cyxwiz::FusedMlp::PlanFor({&policy, &value}, ppo.calls, ppo.one_by_one);
    Check(at_limit.plan.launch == Launch::Together, "the pair at exactly the limit is taken");
    if (at_limit.plan.launch == Launch::Together) {
        cyxwiz::NeuralOpRequest shorter = chains[0];  // the pair's backward, at fewer rows
        shorter.op = cyxwiz::NeuralOp::MlpBackward;
        shorter.target = target;
        shorter.device_resident = true;
        shorter.dtype = cyxwiz::DataType::Float32;
        shorter.training = true;
        shorter.batch = 17;
        shorter.mlp_networks = 2;
        shorter.mlp2_layers = chains[1].mlp_layers;
        for (size_t l = 0; l <= chains[1].mlp_layers; ++l) shorter.mlp2_widths[l] = chains[1].mlp_widths[l];
        Check(cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(shorter) != nullptr,
              "a 17-row last minibatch of the planned pair is taken");
    }
    g_work_limit = 0;
}

// The fused networks' size limit (AboveFusedNetworkLimit): the run's planner
// and Compile's forecast both ask it before any provider, with the limit the
// lookup gives (FusedWorkLimitFor, fused_work_limit.h). Pure: no provider, no
// device.
void CheckSizeLimit() {
    using cyxwiz::rl::AboveFusedNetworkLimit;
    // A limit as the lookup gives it with no Verify measure: a reference figure
    const auto limit = [](std::uint64_t work) {
        cyxwiz::FusedWorkLimit l;
        l.work = work;
        return l;
    };
    const auto words = [](const std::string& size, const std::string& up_to) {
        return size + ". The fused small-network kernels are faster up to " + up_to +
               " rows x weights (a reference figure from a GTX 1050 Ti; Verify measures your GPU)";
    };
    // SAC at HalfCheetah's sizes, batch 256: the actor 17-256-256-12 is
    // 72,960 weights (18,677,760 at 256 rows), each critic 23-256-256-1 71,680
    // (18,350,080)
    const auto sac = cyxwiz::rl::SacNetworkCalls(1, 256);
    std::vector<cyxwiz::NeuralOpRequest> sac_chains{ChainRequest({17, 256, 256, 12})};
    for (int i = 0; i < 4; ++i) sac_chains.push_back(ChainRequest({23, 256, 256, 1}));
    cyxwiz::FusedMlp::Plan plan;
    Check(!AboveFusedNetworkLimit(sac, sac_chains, limit(0), plan), "no limit (0): never above");
    Check(!AboveFusedNetworkLimit(sac, sac_chains, limit(18677760), plan) && plan.refused.empty(),
          "at the limit: under it, the plan untouched");
    Check(AboveFusedNetworkLimit(sac, sac_chains, limit(18677759), plan) &&
              plan.launch == cyxwiz::FusedMlp::Plan::Launch::ArrayFire && plan.refused == std::vector<size_t>{0} &&
              plan.refusal.reason == "dense_chain_above_ceiling" && !plan.refusal.no_provider &&
              plan.provider_id.empty() &&
              plan.refusal.text == words("18,677,760 rows x weights per call", "18,677,759"),
          "one row x weight above: the actor, the largest, is named with its size: " + plan.refusal.text);
    // Between the critics' and the actor's size: the actor alone
    plan = {};
    Check(AboveFusedNetworkLimit(sac, sac_chains, limit(18400000), plan) && plan.refused == std::vector<size_t>{0} &&
              cyxwiz::rl::NetworksNamed(sac, plan.refused) == "actor",
          "only the actor is above 18,400,000: " + cyxwiz::rl::NetworksNamed(sac, plan.refused));
    // TD3 400-300: each critic 33,152,000, the actor 17-400-300-6 32,921,600:
    // the four critics are named, "each"
    const auto td3 = cyxwiz::rl::Td3NetworkCalls(1, 256);
    std::vector<cyxwiz::NeuralOpRequest> td3_chains{ChainRequest({17, 400, 300, 6}), ChainRequest({17, 400, 300, 6})};
    for (int i = 0; i < 4; ++i) td3_chains.push_back(ChainRequest({23, 400, 300, 1}));
    plan = {};
    Check(AboveFusedNetworkLimit(td3, td3_chains, limit(20000000), plan) &&
              cyxwiz::rl::NetworksNamed(td3, plan.refused) == "critic, twin critic, target critic and twin target critic" &&
              plan.refusal.text == words("33,152,000 rows x weights per call each", "20,000,000"),
          "TD3 400-300 at 256: the critics, each above: " + cyxwiz::rl::NetworksNamed(td3, plan.refused) + ": " +
              plan.refusal.text);
    Check(!AboveFusedNetworkLimit(td3, td3_chains, limit(33152000), plan),
          "TD3 400-300 at a limit of its critics' size: under");
    // A measured limit is said with the GPU and the day
    cyxwiz::FusedWorkLimit measured = limit(20000000);
    measured.measured = true;
    measured.device_name = "NVIDIA GeForce Test GPU";
    measured.measured_on = "2026-12-11";
    plan = {};
    Check(AboveFusedNetworkLimit(td3, td3_chains, measured, plan) &&
              plan.refusal.text == "33,152,000 rows x weights per call each. On NVIDIA GeForce Test GPU, the fused "
                                   "small-network kernels are faster up to 20,000,000 rows x weights (measured by "
                                   "Verify on 2026-12-11)",
          "a measured limit's words: " + plan.refusal.text);
    // A pair is counted network by network: PPO's minibatch pair is 5,632
    // rows x weights together, the policy's 3,072 and the value network's
    // 2,560 alone
    const auto ppo = cyxwiz::rl::PpoNetworkCalls(8, 32, 64);
    const std::vector<cyxwiz::NeuralOpRequest> ppo_chains{ChainRequest({4, 8, 2}), ChainRequest({4, 8, 1})};
    plan = {};
    Check(!AboveFusedNetworkLimit(ppo, ppo_chains, limit(3072), plan),
          "a pair whose networks are each at or under the limit is under it, whatever their sum");
    Check(AboveFusedNetworkLimit(ppo, ppo_chains, limit(3071), plan) && plan.refused == std::vector<size_t>{0} &&
              plan.refusal.text == words("3,072 rows x weights per call", "3,071"),
          "one network of the pair above: that network, at its own size: " + plan.refusal.text);
    // A pair of the same size: both named, "each"
    const std::vector<cyxwiz::NeuralOpRequest> twins{ChainRequest({4, 8, 2}), ChainRequest({4, 8, 2})};
    plan = {};
    Check(AboveFusedNetworkLimit(ppo, twins, limit(3071), plan) && plan.refused == std::vector<size_t>({0, 1}) &&
              plan.refusal.text.find("per call each") != std::string::npos,
          "both networks of an even pair: " + plan.refusal.text);

    // Where the lookup has a limit for the RL networks: CUDA's kernels (the
    // reference figure until Verify measured the GPU); the OpenCL provider
    // keeps its own ceiling, the CPU has no fused kernels. A test's limit
    // applies everywhere.
    using cyxwiz::FusedWorkConsumer;
    using cyxwiz::FusedWorkLimitFor;
    const auto rl_limit = [](cyxwiz::DeviceType platform) {
        return FusedWorkLimitFor({platform, 0}, FusedWorkConsumer::RlNetworks).work;
    };
    Check(rl_limit(cyxwiz::DeviceType::CUDA) == cyxwiz::kRlNetworkReferenceWork &&
              rl_limit(cyxwiz::DeviceType::OPENCL) == 0 && rl_limit(cyxwiz::DeviceType::CPU) == 0,
          "the limit is CUDA's");
    cyxwiz::SetFusedWorkLimitForTesting(FusedWorkConsumer::RlNetworks, 1234);
    Check(rl_limit(cyxwiz::DeviceType::CPU) == 1234 && rl_limit(cyxwiz::DeviceType::CUDA) == 1234 &&
              FusedWorkLimitFor({cyxwiz::DeviceType::CUDA, 0}, FusedWorkConsumer::SupervisedChains).work ==
                  cyxwiz::kSupervisedChainReferenceWork,
          "a test's limit applies on every device family, to its consumer only");
    cyxwiz::ResetFusedWorkLimitsForTesting();
    Check(rl_limit(cyxwiz::DeviceType::CPU) == 0, "and is reset");
}

// On a GPU route with a provider that runs the fused MLP: Ran
void CheckRanOnDevice() {
    auto model = Network();
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    if (!fused) {
        std::printf("No provider runs the fused MLP on this device (%s): the Ran check was not run\n", why.c_str());
        return;
    }
    events.clear();
    Check(Run([&] { fused->Forward(Filled({3, 4}, 0.1f), false); }) == Thrown::Nothing, "the fused forward runs");
    Check(OneEvent("fused MLP", "mlp_forward", cyxwiz::NeuralDispatchOutcome::Ran, fused->ProviderId()),
          "the fused forward reports Ran: " + Describe());
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_rl_provider_dispatch")) return 1;
    std::optional<cyxwiz::test::RequestedTestDevice> requested;
    if (!cyxwiz::test::ReadRequestedTestDevice(requested)) return 1;
    // With no device asked for, run where the stub serves (the default device
    // here may be a GPU)
    if (!requested && !cyxwiz::test::ActivateTestDevice({cyxwiz::DeviceType::CPU, 0, "cpu"})) return 1;

    const cyxwiz::ScopedNeuralDispatchObserver observer(&Collect);
    CheckSizeLimit();
    if (cyxwiz::CaptureCurrentNeuralDeviceTarget().platform == cyxwiz::DeviceType::CPU) {
        // The reference GAE before any provider is registered
        cyxwiz::Tensor want_advantages, want_returns;
        cyxwiz::rl::ComputeGae(Filled({5, 2}, 1.0f), Filled({5, 2}, 0.3f),
                               cyxwiz::Tensor::Zeros({5, 2}, cyxwiz::DataType::Float32), Filled({2}, 0.2f), 0.99f,
                               0.95f, want_advantages, want_returns);
        auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
        registry.UnregisterForTesting(kStub);
        registry.Register(std::make_shared<StubRlProvider>());
        CheckFusedMlp();
        CheckPlans();
        CheckAdam();
        CheckPpo(want_advantages, want_returns);
        registry.UnregisterForTesting(kStub);
    } else {
        CheckRanOnDevice();
    }

    if (failures > 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("RL provider dispatch tests passed\n");
    return 0;
}
