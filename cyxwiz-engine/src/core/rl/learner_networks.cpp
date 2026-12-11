#include "learner_networks.h"

#include "../rl_device_presentation.h"

#include <cyxwiz/backend_fallback_reason.h>

#include <algorithm>
#include <atomic>

namespace cyxwiz::rl {

namespace {

// A test's limit, on every device family, while one is set
std::atomic<bool> g_test_limit_set{false};
std::atomic<uint64_t> g_test_limit{0};

// The sum over a network's layers of inputs x units
uint64_t Weights(const NeuralOpRequest& chain) {
    uint64_t weights = 0;
    for (size_t l = 0; l < chain.mlp_layers && l < NeuralOpRequest::kMaxMlpLayers; ++l)
        weights += static_cast<uint64_t>(chain.mlp_widths[l]) * chain.mlp_widths[l + 1];
    return weights;
}

// 20000000 as "20,000,000"
std::string Grouped(uint64_t value) {
    std::string digits = std::to_string(value);
    for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
    return digits;
}

FusedMlpCall Forward(std::vector<size_t> networks, size_t rows, bool keep = false) {
    FusedMlpCall call;
    call.networks = std::move(networks);
    call.rows = std::max<size_t>(rows, 1);
    call.keep = keep;
    return call;
}

// The parameters' gradients, or the input's alone
FusedMlpCall Backward(std::vector<size_t> networks, size_t rows, bool input_only = false) {
    FusedMlpCall call = Forward(std::move(networks), rows);
    call.op = NeuralOp::MlpBackward;
    call.parameter_gradients = !input_only;
    call.input_gradient = input_only;
    return call;
}

}  // namespace

LearnerNetworks PpoNetworkCalls(size_t copies, size_t steps, size_t batch_size) {
    LearnerNetworks n;
    n.names = {"policy network", "value network"};
    n.roles = {NetworkRole::Policy, NetworkRole::Value};
    const size_t minibatch = std::min(std::max<size_t>(batch_size, 1), std::max<size_t>(steps, 1) * std::max<size_t>(copies, 1));
    n.calls = {Forward({0, 1}, copies), Forward({1}, copies), Forward({0, 1}, minibatch, true),
               Backward({0, 1}, minibatch)};
    n.one_by_one = true;
    return n;
}

LearnerNetworks SacNetworkCalls(size_t copies, size_t batch_size) {
    LearnerNetworks n;
    n.names = {"actor", "critic", "twin critic", "target critic", "twin target critic"};
    n.roles = {NetworkRole::Policy, NetworkRole::Q, NetworkRole::Q, NetworkRole::Q, NetworkRole::Q};
    const size_t b = batch_size;
    n.calls = {Forward({0}, copies),       Forward({0}, b),          Forward({3, 4}, b),
               Forward({1, 2}, b, true),   Backward({1, 2}, b),      Forward({0}, b, true),
               Forward({1, 2}, b, true),   Backward({1, 2}, b, true), Backward({0}, b)};
    return n;
}

LearnerNetworks Td3NetworkCalls(size_t copies, size_t batch_size) {
    LearnerNetworks n;
    n.names = {"actor", "target actor", "critic", "twin critic", "target critic", "twin target critic"};
    n.roles = {NetworkRole::Policy, NetworkRole::Policy, NetworkRole::Q,
               NetworkRole::Q,      NetworkRole::Q,      NetworkRole::Q};
    const size_t b = batch_size;
    n.calls = {Forward({0}, copies),     Forward({1}, b),        Forward({4, 5}, b),
               Forward({2, 3}, b, true), Backward({2, 3}, b),    Forward({0}, b, true),
               Forward({2}, b, true),    Backward({2}, b, true), Backward({0}, b)};
    return n;
}

LearnerNetworks DqnNetworkCalls(size_t copies, size_t batch_size) {
    LearnerNetworks n;
    n.names = {"Q network", "target Q network"};
    n.roles = {NetworkRole::Q, NetworkRole::Q};
    n.calls = {Forward({0}, copies), Forward({1}, batch_size), Forward({0}, batch_size, true),
               Backward({0}, batch_size)};
    return n;
}

std::string NetworksNamed(const LearnerNetworks& learner, const std::vector<size_t>& which) {
    std::string words;
    for (size_t k = 0; k < which.size(); ++k) {
        if (which[k] >= learner.names.size()) continue;
        if (!words.empty()) words += k + 1 == which.size() ? " and " : ", ";
        words += learner.names[which[k]];
    }
    return words;
}

uint64_t FusedNetworkLimitWork(DeviceType platform) {
    if (g_test_limit_set.load()) return g_test_limit.load();
    return platform == DeviceType::CUDA ? kFusedNetworkLimitWork : 0;
}

void SetFusedNetworkLimitForTesting(uint64_t work) {
    g_test_limit.store(work);
    g_test_limit_set.store(true);
}

void ResetFusedNetworkLimitForTesting() {
    g_test_limit_set.store(false);
    g_test_limit.store(0);
}

bool AboveFusedNetworkLimit(const LearnerNetworks& learner, const std::vector<NeuralOpRequest>& chains, uint64_t limit,
                            FusedMlp::Plan& plan) {
    if (limit == 0) return false;
    // The largest work one network gets in one call, and every network that gets it
    uint64_t largest = 0;
    std::vector<size_t> which;
    for (const FusedMlpCall& call : learner.calls) {
        for (const size_t network : call.networks) {
            if (network >= chains.size()) continue;
            const uint64_t work = static_cast<uint64_t>(call.rows) * Weights(chains[network]);
            if (work > largest) {
                largest = work;
                which = {network};
            } else if (work == largest && std::find(which.begin(), which.end(), network) == which.end()) {
                which.push_back(network);
            }
        }
    }
    if (largest <= limit) return false;
    std::sort(which.begin(), which.end());
    plan = FusedMlp::Plan{};
    plan.launch = FusedMlp::Plan::Launch::ArrayFire;
    plan.refused = which;
    plan.refusal.reason = BackendFallbackReasonName(BackendFallbackReason::DenseChainAboveCeiling);
    plan.refusal.text = Grouped(largest) + " rows x weights per call" + (which.size() > 1 ? " each" : "") +
                        ", above the limit of " + Grouped(limit) + rl_device::kFusedNetworkLimitWords;
    plan.detail = plan.refusal.text;
    return true;
}

}  // namespace cyxwiz::rl
