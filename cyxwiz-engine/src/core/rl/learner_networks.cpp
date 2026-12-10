#include "learner_networks.h"

#include <algorithm>

namespace cyxwiz::rl {

namespace {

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

}  // namespace cyxwiz::rl
