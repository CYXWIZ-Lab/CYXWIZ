#include "trained_policy.h"

#include "../../plugin/environment_text.h"
#include "../dense_activation_configuration_policy.h"
#include "../normalization_regularization_configuration_policy.h"
#include "../execution_device_preferences.h"
#include "../formats/cyxmodel_format.h"
#include "../graph_compiler.h"
#include "../graph_document.h"
#include "../model_builder.h"
#include "../model_parameter_count.h"
#include "../path_text.h"
#include "engine_terms.h"

#include <cyxwiz/rl/sac.h>
#include <cyxwiz/rl/dqn.h>
#include <cyxwiz/rl/td3.h>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <cstdio>
#include <cstring>

namespace cyxwiz::rl {

namespace {

using json = nlohmann::json;

// 1: PPO. 2: SAC. 3: TD3. 4: DQN (an older Engine refuses each newer one as
// newer); each learner keeps its own number
constexpr int kPpoPolicySchema = 1;
constexpr int kSacPolicySchema = 2;
constexpr int kTd3PolicySchema = 3;
constexpr int kDqnPolicySchema = 4;
constexpr int kPolicySchema = kDqnPolicySchema;  // the newest this Engine reads

int PolicySchema(RLAlgorithm algorithm) {
    switch (algorithm) {
        case RLAlgorithm::SAC:
            return kSacPolicySchema;
        case RLAlgorithm::TD3:
            return kTd3PolicySchema;
        case RLAlgorithm::DQN:
            return kDqnPolicySchema;
        case RLAlgorithm::PPO:
            break;
    }
    return kPpoPolicySchema;
}

// Include the output modules in the chain used by construction and export.
std::vector<CompiledLayer> WithOutput(const std::vector<CompiledLayer>& hidden, size_t outputs,
                                      const char* what, bool tanh) {
    std::vector<CompiledLayer> layers = hidden;
    CompiledLayer head;
    head.type = gui::NodeType::Dense;
    head.name = std::string(what) + " output";
    head.units = static_cast<int>(outputs);
    head.parameters["units"] = std::to_string(outputs);
    layers.push_back(head);
    if (tanh) {
        CompiledLayer squash;
        squash.type = gui::NodeType::Tanh;
        squash.name = std::string(what) + " tanh";
        layers.push_back(squash);
    }
    return layers;
}

// Serialize the acting chain once at export. The simulator never needs to
// interpret an Engine graph, or guess which of the saved networks to run.
json ActingDescription(const RLTrainingConfiguration& config, bool normalize) {
    using Node = gui::NodeType;
    const bool dqn = config.algorithm == RLAlgorithm::DQN;
    const bool td3 = config.algorithm == RLAlgorithm::TD3;
    const bool sac = config.algorithm == RLAlgorithm::SAC;
    const std::string role = dqn ? "q" : (sac || td3) ? "actor" : "policy";
    const auto layers = WithOutput(dqn ? config.q_layers : config.policy_layers,
                                   (sac ? 2 : 1) * config.policy_outputs, role.c_str(), td3);
    json chain = json::array();
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const std::string prefix = role + ".layer" + std::to_string(i) + ".";
        DenseActivationConfiguration activation;
        if (auto problem = ResolveDenseActivationConfiguration(layer.type, layer.parameters, activation,
                                                                 layer.units, layer.negative_slope, layer.alpha))
            throw std::runtime_error(*problem);
        json op;
        switch (layer.type) {
            case Node::Dropout: continue;  // No operation at inference, still counts in the tensor names.
            case Node::Dense:
                op = {{"kind", "dense"}, {"weight", prefix + "weight"}, {"bias", prefix + "bias"}};
                break;
            case Node::LayerNorm: {
                NormalizationRegularizationConfiguration norm;
                if (auto problem = ResolveNormalizationRegularizationConfiguration(layer.type, layer.parameters, norm))
                    throw std::runtime_error(*problem);
                op = {{"kind", "layer_norm"}, {"epsilon", norm.epsilon}};
                if (norm.elementwise_affine) {
                    op["gamma"] = prefix + "gamma";
                    op["beta"] = prefix + "beta";
                }
                break;
            }
            case Node::LeakyReLU: op = {{"kind", "leaky_relu"}, {"slope", activation.negative_slope}}; break;
            case Node::ELU: op = {{"kind", "elu"}, {"alpha", activation.elu_alpha}}; break;
            case Node::ReLU: op["kind"] = "relu"; break;
            case Node::SELU: op["kind"] = "selu"; break;
            case Node::GELU: op["kind"] = "gelu_tanh"; break;
            case Node::Swish: op["kind"] = "swish"; break;
            case Node::Mish: op["kind"] = "mish"; break;
            case Node::Hardswish: op["kind"] = "hardswish"; break;
            case Node::Hardsigmoid: op["kind"] = "hardsigmoid"; break;
            case Node::ReLU6: op["kind"] = "relu6"; break;
            case Node::Sigmoid: op["kind"] = "sigmoid"; break;
            case Node::Tanh: op["kind"] = "tanh"; break;
            case Node::Softmax: op["kind"] = "softmax"; break;
            default: throw std::runtime_error("Cannot export acting layer " + layer.name);
        }
        chain.push_back(std::move(op));
    }
    auto prepare = json::array();
    if (normalize) prepare.push_back("normalize");
    const char* output = sac ? "tanh_scale" : td3 ? "scale" : config.environment.OneChoice() ? "highest" : "limits";
    return {{"version", 1}, {"network", role}, {"inputs", config.observation_size},
            {"prepare", prepare}, {"layers", std::move(chain)}, {"output", output}};
}

// The graph's layers plus the head's output layer (and a tanh after it:
// TD3's actor), not initialised
std::unique_ptr<IExecutableModel> Layers(const std::vector<CompiledLayer>& hidden, size_t inputs, size_t outputs,
                                         const char* what, std::string& error, bool tanh = false) {
    auto built = BuildNetworkFromLayers(WithOutput(hidden, outputs, what, tanh), inputs);
    if (!built.ok()) {
        error = std::string("The ") + what + " network could not be built: " + built.error_message;
        return nullptr;
    }
    return std::move(built.model);
}

// PPO's: initialised as SB3's MlpPolicy (orthogonal, output_gain on the output layer)
std::unique_ptr<IExecutableModel> Network(const std::vector<CompiledLayer>& hidden, size_t inputs, size_t outputs,
                                          float output_gain, const char* what, std::string& error) {
    auto model = Layers(hidden, inputs, outputs, what, error);
    if (model) InitializeLikeStableBaselines3(*model, output_gain);
    return model;
}

bool ToDType(DataType type, TensorDType& out) {
    switch (type) {
        case DataType::Float32: out = TensorDType::Float32; return true;
        case DataType::Float64: out = TensorDType::Float64; return true;
        case DataType::Int32: out = TensorDType::Int32; return true;
        case DataType::Int64: out = TensorDType::Int64; return true;
        case DataType::UInt8: out = TensorDType::UInt8; return true;
        default: return false;
    }
}

DataType FromDType(TensorDType type) {
    switch (type) {
        case TensorDType::Float64: return DataType::Float64;
        case TensorDType::Int32: return DataType::Int32;
        case TensorDType::Int64: return DataType::Int64;
        case TensorDType::UInt8: return DataType::UInt8;
        default: return DataType::Float32;
    }
}

std::vector<uint8_t> Bytes(const Tensor& t) {
    std::vector<uint8_t> out(t.NumBytes());
    if (const void* data = t.ReadData(); data && !out.empty()) std::memcpy(out.data(), data, out.size());
    return out;
}

std::vector<int64_t> Shape(const Tensor& t) { return {t.Shape().begin(), t.Shape().end()}; }

Tensor FromBytes(const std::vector<uint8_t>& data, const std::vector<int64_t>& shape, TensorDType dtype) {
    return Tensor(std::vector<size_t>(shape.begin(), shape.end()), data.data(), FromDType(dtype));
}

json UpdateToJson(const PpoUpdateMetrics& m) {
    const auto number = [](float v) { return std::isfinite(v) ? json(v) : json(nullptr); };
    return {{"update", m.update},
            {"timesteps", m.timesteps},
            {"episodes", m.episodes},
            {"mean_episode_return", number(m.mean_episode_return)},
            {"mean_episode_length", number(m.mean_episode_length)},
            {"learning_rate", number(m.learning_rate)},
            {"loss", number(m.loss)},
            {"policy_loss", number(m.policy_loss)},
            {"value_loss", number(m.value_loss)},
            {"entropy_loss", number(m.entropy_loss)},
            {"approx_kl", number(m.approx_kl)},
            {"clip_fraction", number(m.clip_fraction)},
            {"explained_variance", number(m.explained_variance)},
            {"std", number(m.std)},
            {"steps_per_second", number(m.steps_per_second)},
            {"reached_target", m.reached_target}};
}

PpoUpdateMetrics UpdateFromJson(const json& j) {
    const auto number = [&j](const char* key) {
        return j.contains(key) && j[key].is_number() ? j[key].get<float>() : std::numeric_limits<float>::quiet_NaN();
    };
    PpoUpdateMetrics m;
    m.update = j.value("update", 0);
    m.timesteps = j.value("timesteps", int64_t{0});
    m.episodes = j.value("episodes", 0);
    m.mean_episode_return = number("mean_episode_return");
    m.mean_episode_length = number("mean_episode_length");
    m.learning_rate = number("learning_rate");
    m.loss = number("loss");
    m.policy_loss = number("policy_loss");
    m.value_loss = number("value_loss");
    m.entropy_loss = number("entropy_loss");
    m.approx_kl = number("approx_kl");
    m.clip_fraction = number("clip_fraction");
    m.explained_variance = number("explained_variance");
    m.std = number("std");
    m.steps_per_second = number("steps_per_second");
    m.reached_target = j.value("reached_target", false);
    return m;
}

json ReportToJson(const OffPolicyUpdateMetrics& m) {
    const auto number = [](float v) { return std::isfinite(v) ? json(v) : json(nullptr); };
    return {{"report", m.report},
            {"timesteps", m.timesteps},
            {"updates", m.updates},
            {"learning", m.learning},
            {"episodes", m.episodes},
            {"mean_episode_return", number(m.mean_episode_return)},
            {"mean_episode_length", number(m.mean_episode_length)},
            {"learning_rate", number(m.learning_rate)},
            {"critic_loss", number(m.critic_loss)},
            {"actor_loss", number(m.actor_loss)},
            {"ent_coef", number(m.ent_coef)},
            {"ent_coef_loss", number(m.ent_coef_loss)},
            {"mean_q", number(m.mean_q)},
            {"exploration_rate", number(m.exploration_rate)},
            {"buffer_size", m.buffer_size},
            {"buffer_capacity", m.buffer_capacity},
            {"buffer_bytes", m.buffer_bytes},
            {"steps_per_second", number(m.steps_per_second)},
            {"reached_target", m.reached_target}};
}

OffPolicyUpdateMetrics ReportFromJson(const json& j) {
    const auto number = [&j](const char* key) {
        return j.contains(key) && j[key].is_number() ? j[key].get<float>() : std::numeric_limits<float>::quiet_NaN();
    };
    OffPolicyUpdateMetrics m;
    m.report = j.value("report", 0);
    m.timesteps = j.value("timesteps", int64_t{0});
    m.updates = j.value("updates", int64_t{0});
    m.learning = j.value("learning", false);
    m.episodes = j.value("episodes", 0);
    m.mean_episode_return = number("mean_episode_return");
    m.mean_episode_length = number("mean_episode_length");
    m.learning_rate = number("learning_rate");
    m.critic_loss = number("critic_loss");
    m.actor_loss = number("actor_loss");
    m.ent_coef = number("ent_coef");
    m.ent_coef_loss = number("ent_coef_loss");
    m.mean_q = number("mean_q");
    m.exploration_rate = number("exploration_rate");
    m.buffer_size = j.value("buffer_size", int64_t{0});
    m.buffer_capacity = j.value("buffer_capacity", int64_t{0});
    m.buffer_bytes = j.value("buffer_bytes", uint64_t{0});
    m.steps_per_second = number("steps_per_second");
    m.reached_target = j.value("reached_target", false);
    return m;
}

// Optimizer states in optimizer/: "states" (JSON: each state's type,
// learning rate, step count, hyperparameters and tensor list) and one
// "<state>__<n>" file per tensor with the weights' header. The names hold no
// '.' or '/', which the package writer would rewrite.
std::map<std::string, std::vector<uint8_t>> OptimizerFiles(const std::map<std::string, OptimizerState>& states,
                                                           std::string& error) {
    formats::CyxModelFormat format;
    std::map<std::string, std::vector<uint8_t>> files;
    json index = json::object();
    for (const auto& [key, state] : states) {
        json tensors = json::array();
        int n = 0;
        for (const auto& [name, tensor] : state.tensors) {
            TensorDType dtype;
            if (!ToDType(tensor.GetDataType(), dtype)) {
                error = "The " + key + " optimizer's state '" + name + "' has a type a .cyxmodel cannot hold.";
                return {};
            }
            const std::string file = key + "__" + std::to_string(n++);
            files[file] = format.SerializeTensorWithHeader(Bytes(tensor), Shape(tensor), dtype);
            tensors.push_back({{"name", name}, {"file", file}});
        }
        index[key] = {{"schema_version", state.schema_version},
                      {"optimizer_type", state.optimizer_type},
                      {"learning_rate", state.learning_rate},
                      {"step_count", state.step_count},
                      {"hyperparameters", state.hyperparameters},
                      {"tensors", tensors}};
    }
    const std::string text = index.dump();
    files["states"] = std::vector<uint8_t>(text.begin(), text.end());
    return files;
}

bool OptimizerStates(const std::map<std::string, std::vector<uint8_t>>& files,
                     std::map<std::string, OptimizerState>& states, std::string& error) {
    const auto index_it = files.find("states");
    if (index_it == files.end()) return true;  // saved without them
    formats::CyxModelFormat format;
    const json index = json::parse(index_it->second.begin(), index_it->second.end());
    for (const auto& [key, s] : index.items()) {
        OptimizerState state;
        state.schema_version = s.at("schema_version").get<int>();
        state.optimizer_type = s.at("optimizer_type").get<std::string>();
        state.learning_rate = s.at("learning_rate").get<double>();
        state.step_count = s.at("step_count").get<int>();
        state.hyperparameters = s.at("hyperparameters").get<std::map<std::string, double>>();
        for (const auto& t : s.at("tensors")) {
            const auto file = files.find(t.at("file").get<std::string>());
            std::vector<uint8_t> data;
            std::vector<int64_t> shape;
            TensorDType dtype{};
            if (file == files.end() || !format.DeserializeTensorWithHeader(file->second, data, shape, dtype)) {
                error = "The " + key + " optimizer's state is incomplete.";
                return false;
            }
            state.tensors[t.at("name").get<std::string>()] = FromBytes(data, shape, dtype);
        }
        states[key] = std::move(state);
    }
    return true;
}

}  // namespace

PolicyDeviceScope::PolicyDeviceScope(const TrainedPolicy& p) : PolicyDeviceScope(p.device_type, p.device_id) {}

PolicyDeviceScope::PolicyDeviceScope(DeviceType type, int id) : target_(NeuralDeviceTarget{type, id}) {
    const auto* current = Device::GetCurrentDevice();
    if (current && current->GetType() == type && current->GetDeviceId() == id) return;
    if (current) previous_ = std::make_pair(current->GetType(), current->GetDeviceId());
    const auto activation = Device(type, id).ActivateExact(false);
    if (!activation.success) throw std::runtime_error("the policy's device did not start: " + activation.message);
    switched_ = true;
}

PolicyDeviceScope::~PolicyDeviceScope() {
    if (switched_ && previous_) Device(previous_->first, previous_->second).ActivateExact(false);
}

namespace {

// The parameters of `model` from the package's "<prefix><name>" weights
bool SetWeights(IExecutableModel& model, const std::string& prefix,
                const std::map<std::string, std::vector<uint8_t>>& weights,
                const std::map<std::string, std::vector<int64_t>>& shapes,
                const std::map<std::string, TensorDType>& dtypes, const char* what, std::string& error) {
    auto params = model.GetParameters();
    for (auto& [name, tensor] : params) {
        const auto key = prefix + name;
        const auto data = weights.find(key);
        if (data == weights.end()) {
            error = std::string("The saved ") + what + " network has no '" + name + "': the graph's layers differ from it.";
            return false;
        }
        const auto& shape = shapes.at(key);
        if (shape != Shape(tensor)) {
            const auto text = [](const std::vector<int64_t>& s) {
                std::string out;
                for (size_t i = 0; i < s.size(); ++i) out += (i ? " x " : "") + std::to_string(s[i]);
                return out;
            };
            error = std::string("The saved ") + what + " network's '" + name + "' is " + text(shape) +
                    "; the graph builds " + text(Shape(tensor)) + ".";
            return false;
        }
        tensor = FromBytes(data->second, shape, dtypes.at(key));
    }
    model.SetParameters(params);
    return true;
}

// SAC's and TD3's twin critics and their targets from the package
template <class Networks>
bool SetCriticWeights(Networks& n, const std::map<std::string, std::vector<uint8_t>>& weights,
                      const std::map<std::string, std::vector<int64_t>>& shapes,
                      const std::map<std::string, TensorDType>& dtypes, std::string& error) {
    return SetWeights(*n.q1, "q1.", weights, shapes, dtypes, "first Q", error) &&
           SetWeights(*n.q2, "q2.", weights, shapes, dtypes, "second Q", error) &&
           SetWeights(*n.q1_target, "q1_target.", weights, shapes, dtypes, "first target Q", error) &&
           SetWeights(*n.q2_target, "q2_target.", weights, shapes, dtypes, "second target Q", error);
}

}  // namespace

std::unique_ptr<IExecutableModel> BuildRLPolicyNetwork(const RLTrainingConfiguration& config, std::string& error) {
    return Network(config.policy_layers, config.observation_size, config.policy_outputs, 0.01f, "policy", error);
}

namespace {
// The off-policy learners' (SAC, TD3, DQN): initialised as PyTorch's nn.Linear (SB3 keeps that for them)
std::unique_ptr<IExecutableModel> TorchLike(const std::vector<CompiledLayer>& hidden, size_t inputs, size_t outputs,
                                            const char* what, std::string& error, bool tanh = false) {
    auto model = Layers(hidden, inputs, outputs, what, error, tanh);
    if (model) InitializeLikeTorchLinear(*model);
    return model;
}

// SAC's and TD3's twin critics, [observation | action] -> [B, 1]
template <class Networks>
bool BuildCritics(const RLTrainingConfiguration& config, Networks& networks, std::string& error) {
    const size_t q_inputs = config.observation_size + config.policy_outputs;
    networks.q1 = TorchLike(config.q_layers, q_inputs, 1, "first Q", error);
    if (!networks.q1) return false;
    networks.q2 = TorchLike(config.q_layers, q_inputs, 1, "second Q", error);
    return networks.q2 != nullptr;
}

// Their targets, not initialised: the learner copies the critics' weights into them
template <class Networks>
bool BuildCriticTargets(const RLTrainingConfiguration& config, Networks& networks, std::string& error) {
    const size_t q_inputs = config.observation_size + config.policy_outputs;
    networks.q1_target = Layers(config.q_layers, q_inputs, 1, "first target Q", error);
    networks.q2_target = networks.q1_target ? Layers(config.q_layers, q_inputs, 1, "second target Q", error) : nullptr;
    return networks.q1_target && networks.q2_target;
}

// The twin critics and their targets moved into a policy
template <class Networks>
void TakeCritics(Networks& n, TrainedPolicy& out) {
    out.q1 = std::move(n.q1);
    out.q2 = std::move(n.q2);
    out.q1_target = std::move(n.q1_target);
    out.q2_target = std::move(n.q2_target);
}

// An off-policy run's policy without its networks (the caller moves them in):
// the graph, the observation statistics, the optimizers, the reports, and the
// steps and mean return of the last report
template <class TrainedState>
std::unique_ptr<TrainedPolicy> OffPolicyRecord(const RLTrainingConfiguration& config, std::string graph_json,
                                               TrainedState& state, std::vector<OffPolicyUpdateMetrics> reports) {
    auto out = std::make_unique<TrainedPolicy>();
    out->config = config;
    out->graph_json = std::move(graph_json);
    out->normalizer = std::move(state.normalizer);
    out->optimizers = std::move(state.optimizers);
    out->reports = std::move(reports);
    if (!out->reports.empty()) {
        out->steps = out->reports.back().timesteps;
        out->mean_return = out->reports.back().mean_episode_return;
    }
    return out;
}
}  // namespace

std::unique_ptr<IExecutableModel> BuildSacActorNetwork(const RLTrainingConfiguration& config, std::string& error) {
    return TorchLike(config.policy_layers, config.observation_size, 2 * config.policy_outputs, "actor", error);
}

bool BuildSacNetworks(const RLTrainingConfiguration& config, SacNetworks& networks, std::string& error) {
    networks.actor = BuildSacActorNetwork(config, error);
    return networks.actor && BuildCritics(config, networks, error) && BuildCriticTargets(config, networks, error);
}

std::unique_ptr<IExecutableModel> BuildTd3ActorNetwork(const RLTrainingConfiguration& config, std::string& error) {
    return TorchLike(config.policy_layers, config.observation_size, config.policy_outputs, "actor", error, true);
}

bool BuildTd3Networks(const RLTrainingConfiguration& config, Td3Networks& networks, std::string& error) {
    networks.actor = BuildTd3ActorNetwork(config, error);
    if (!networks.actor || !BuildCritics(config, networks, error)) return false;
    // The targets start as copies (Td3Learner copies the weights)
    networks.actor_target =
        Layers(config.policy_layers, config.observation_size, config.policy_outputs, "target actor", error, true);
    return networks.actor_target && BuildCriticTargets(config, networks, error);
}

std::unique_ptr<IExecutableModel> BuildDqnQNetwork(const RLTrainingConfiguration& config, std::string& error) {
    return TorchLike(config.q_layers, config.observation_size, config.policy_outputs, "Q", error);
}

bool BuildDqnNetworks(const RLTrainingConfiguration& config, DqnNetworks& networks, std::string& error) {
    networks.q = BuildDqnQNetwork(config, error);
    if (!networks.q) return false;
    // The target starts as a copy (DqnLearner copies the weights)
    networks.q_target = Layers(config.q_layers, config.observation_size, config.policy_outputs, "target Q", error);
    return networks.q_target != nullptr;
}

bool BuildRLNetworks(const RLTrainingConfiguration& config, std::unique_ptr<IExecutableModel>& policy,
                     std::unique_ptr<IExecutableModel>& value, std::string& error) {
    policy = BuildRLPolicyNetwork(config, error);
    if (!policy) return false;
    value = Network(config.value_layers, config.observation_size, 1, 1.0f, "value", error);
    return value != nullptr;
}

std::unique_ptr<TrainedPolicy> MakeTrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                 PpoTrainedState state, std::vector<PpoUpdateMetrics> updates) {
    auto out = std::make_unique<TrainedPolicy>();
    out->config = config;
    out->graph_json = std::move(graph_json);
    out->policy = std::move(state.policy);
    out->value = std::move(state.value);
    out->log_std = state.log_std;
    out->normalizer = std::move(state.normalizer);
    out->optimizers = std::move(state.optimizers);
    out->updates = std::move(updates);
    if (!out->updates.empty()) {
        out->steps = out->updates.back().timesteps;
        out->mean_return = out->updates.back().mean_episode_return;
    }
    return out;
}

std::unique_ptr<TrainedPolicy> MakeSacTrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                    SacTrainedState state, std::vector<OffPolicyUpdateMetrics> reports) {
    auto out = OffPolicyRecord(config, std::move(graph_json), state, std::move(reports));
    out->policy = std::move(state.networks.actor);
    TakeCritics(state.networks, *out);
    out->log_ent_coef = state.log_ent_coef;
    return out;
}

std::unique_ptr<TrainedPolicy> MakeTd3TrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                    Td3TrainedState state, std::vector<OffPolicyUpdateMetrics> reports) {
    auto out = OffPolicyRecord(config, std::move(graph_json), state, std::move(reports));
    out->policy = std::move(state.networks.actor);
    out->actor_target = std::move(state.networks.actor_target);
    TakeCritics(state.networks, *out);
    return out;
}

std::unique_ptr<TrainedPolicy> MakeDqnTrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                    DqnTrainedState state, std::vector<OffPolicyUpdateMetrics> reports) {
    auto out = OffPolicyRecord(config, std::move(graph_json), state, std::move(reports));
    out->policy = std::move(state.networks.q);
    out->q_target = std::move(state.networks.q_target);
    return out;
}

std::vector<float> PolicyActions(TrainedPolicy& p, const std::vector<float>& observations, size_t rows, bool best,
                                 uint64_t seed) {
    const std::lock_guard<std::mutex> lock(p.in_use);
    const PolicyDeviceScope on_its_device(p);
    const auto& info = p.config.environment;
    const size_t obs_size = p.config.observation_size;
    if (!rows || !obs_size || observations.size() / obs_size != rows || observations.size() % obs_size)
        throw std::invalid_argument("Policy observation batch does not match the configured row count and width.");
    // Tensor owns a copy. Normalize that buffer, leaving the environment's raw rows untouched.
    Tensor input({rows, obs_size}, observations.data());
    if (p.normalizer) p.normalizer->NormalizeObservations(input.MutableData<float>(), rows);
    if (p.IsDqn()) {  // the highest Q; sampled: epsilon-greedy at the run's final epsilon
        p.policy->SetTraining(false);
        const Tensor greedy = DqnGreedyActions(p.policy->Forward(input));
        const float* data = greedy.ReadData<float>();
        std::vector<float> actions(data, data + rows);
        if (!best) {
            SplitMix64 random(seed);
            EpsilonGreedy(actions, p.config.dqn.exploration_final_eps, p.config.policy_outputs,
                          [&random]() { return random.Next(); });
        }
        return actions;
    }
    if (p.IsOffPolicy()) {  // [-1, 1] from the actor, then the bounds, as the trainers step them
        const size_t act = static_cast<size_t>(info.ActionSize());
        Tensor chosen;
        if (p.IsTd3()) {  // its own action; sampled: plus its exploration noise
            p.policy->SetTraining(false);
            chosen = p.policy->Forward(input);
            if (!best && p.config.td3.action_noise)
                chosen = Td3ExploreActions(chosen, SacNoise(rows, act, seed), p.config.td3.action_noise_std);
        } else if (best) {
            chosen = SacActorActions(*p.policy, input, act, nullptr);
        } else {
            const Tensor noise = SacNoise(rows, act, seed);
            chosen = SacActorActions(*p.policy, input, act, &noise);
        }
        const float* data = chosen.ReadData<float>();
        std::vector<float> actions(data, data + rows * act);
        for (size_t i = 0; i < actions.size(); ++i) {
            const float low = info.actions[i % act].low, high = info.actions[i % act].high;
            actions[i] = std::clamp(low + 0.5f * (actions[i] + 1.0f) * (high - low), low, high);
        }
        return actions;
    }
    p.policy->SetTraining(false);
    Tensor head = p.policy->Forward(input);
    const size_t outputs = p.config.policy_outputs;
    std::vector<float> actions;
    if (info.OneChoice()) {
        actions.resize(rows);
        if (best) {  // the most likely choice of each row
            const float* logits = head.ReadData<float>();
            for (size_t r = 0; r < rows; ++r) {
                const float* row = logits + r * outputs;
                actions[r] = static_cast<float>(std::max_element(row, row + outputs) - row);
            }
        } else {
            const Tensor drawn = SampleCategorical(head, seed);
            const float* data = drawn.ReadData<float>();
            std::copy(data, data + rows, actions.begin());
        }
        return actions;
    }
    // For deterministic PPO the head already holds the desired means.
    if (!best) head = SampleGaussian(head, p.log_std, seed);
    const float* data = head.ReadData<float>();
    const size_t act = static_cast<size_t>(info.ActionSize());
    actions.assign(data, data + rows * act);
    for (size_t i = 0; i < actions.size(); ++i)
        actions[i] = std::clamp(actions[i], info.actions[i % act].low, info.actions[i % act].high);
    return actions;
}

std::string PolicyMismatch(const TrainedPolicy& p, const RLTrainingConfiguration& graph) {
    if (p.config.environment_key != graph.environment_key)
        return "This policy plays " + p.config.environment.id + "; this graph's Environment is " +
               graph.environment.id + ".";
    const auto learner = [](RLAlgorithm a) { return std::string(RLAlgorithmName(a)); };
    if (p.config.algorithm != graph.algorithm)
        return "This policy was trained by " + learner(p.config.algorithm) + "; this graph's learner is " +
               learner(graph.algorithm) + ".";
    const auto widths = [](const std::vector<CompiledLayer>& layers) {
        std::string text;
        for (const auto& l : layers)
            if (l.units > 0) text += (text.empty() ? "" : "-") + std::to_string(l.units);
        return text.empty() ? std::string("no") : text;
    };
    const auto kinds = [](const std::vector<CompiledLayer>& layers) {
        std::vector<int> out;
        for (const auto& l : layers) out.push_back(static_cast<int>(l.type));
        return out;
    };
    if (p.IsDqn()) {  // one network, the Q layers
        const bool same = widths(p.config.q_layers) == widths(graph.q_layers) &&
                          kinds(p.config.q_layers) == kinds(graph.q_layers);
        if (!same)
            return "The policy was trained on " + widths(p.config.q_layers) + " Q layers; this graph has " +
                   widths(graph.q_layers) + ".";
        return {};
    }
    // The second network: PPO's value layers, SAC's and TD3's Q layers
    const bool q = p.IsOffPolicy();
    const auto& own = q ? p.config.q_layers : p.config.value_layers;
    const auto& theirs = q ? graph.q_layers : graph.value_layers;
    const bool same = widths(p.config.policy_layers) == widths(graph.policy_layers) && widths(own) == widths(theirs) &&
                      kinds(p.config.policy_layers) == kinds(graph.policy_layers) && kinds(own) == kinds(theirs);
    if (!same)
        return "The policy was trained on " + widths(p.config.policy_layers) + " policy and " + widths(own) +
               (q ? " Q" : " value") + " layers; this graph has " + widths(graph.policy_layers) + " and " +
               widths(theirs) + ".";
    return {};
}

namespace {

// A policy's parts by the names its file gives them
PolicyParts PartsOf(const TrainedPolicy& p) {
    PolicyParts parts;
    if (p.IsDqn()) {
        parts.networks = {{"q", p.policy.get()}, {"q_target", p.q_target.get()}};
    } else if (p.IsOffPolicy()) {
        parts.networks = {{"actor", p.policy.get()},
                          {"q1", p.q1.get()},
                          {"q2", p.q2.get()},
                          {"q1_target", p.q1_target.get()},
                          {"q2_target", p.q2_target.get()}};
        if (p.IsTd3()) parts.networks.push_back({"actor_target", p.actor_target.get()});
        if (p.IsSac()) parts.tensors.push_back({"log_ent_coef", p.log_ent_coef});
    } else {
        parts.networks = {{"policy", p.policy.get()}, {"value", p.value.get()}};
        if (!p.config.environment.OneChoice()) parts.tensors.push_back({"log_std", p.log_std});
    }
    parts.normalizer = p.normalizer.get();
    parts.optimizers = p.optimizers;
    return parts;
}

}  // namespace

bool SnapshotPolicy(const PolicyParts& parts, PolicySnapshot& out, std::string& error) {
    error.clear();
    out = {};
    try {
        const auto add = [&out](const std::string& name, const Tensor& t) {
            TensorDType dtype;
            if (!ToDType(t.GetDataType(), dtype)) throw std::runtime_error("'" + name + "' has an unsupported type");
            const auto total = CheckedParameterSum(out.parameters, t.NumElements());
            if (t.Shape().size() == 2 && out.layers == (std::numeric_limits<int>::max)())
                throw std::overflow_error("Too many policy layers");
            out.weights[name] = Bytes(t);
            out.shapes[name] = Shape(t);
            out.dtypes[name] = dtype;
            out.parameters = total;
            if (t.Shape().size() == 2) ++out.layers;
        };
        for (const auto& [role, network] : parts.networks) {
            for (const auto& [name, t] : network->GetParameters()) add(std::string(role) + "." + name, t);
            out.networks.emplace_back(role);
        }
        for (const auto& [name, t] : parts.tensors) {
            add(name, t);
            out.tensors.emplace_back(name);
        }
        if (parts.normalizer) out.normalizer = *parts.normalizer;
        out.optimizers = OptimizerFiles(parts.optimizers, error);
        out.has_optimizers = !parts.optimizers.empty();
        return error.empty();
    } catch (const std::exception& e) {
        error = std::string("The policy could not be saved: ") + e.what();
        return false;
    }
}

bool SnapshotTrainedPolicy(const TrainedPolicy& p, PolicySnapshot& out, std::string& error) {
    try {
        // The networks are held only while their numbers are copied
        const std::lock_guard<std::mutex> lock(p.in_use);
        const PolicyDeviceScope on_its_device(p);
        return SnapshotPolicy(PartsOf(p), out, error);
    } catch (const std::exception& e) {
        error = std::string("The policy could not be saved: ") + e.what();
        return false;
    }
}

PolicySnapshot WithoutOptimizers(PolicySnapshot snapshot) {
    std::string ignored;
    snapshot.optimizers = OptimizerFiles({}, ignored);
    snapshot.has_optimizers = false;
    return snapshot;
}

bool WritePolicyFile(const PolicyRecord& record, const PolicySnapshot& snapshot, const std::filesystem::path& path,
                     std::string& error) {
    error.clear();
    try {
        const RLTrainingConfiguration& config = *record.config;
        const auto& info = config.environment;
        const bool q = IsOffPolicy(config.algorithm);
        json networks = json::object();
        for (const auto& name : snapshot.networks) networks[name] = name + ".";
        for (const auto& name : snapshot.tensors) networks[name] = name;
        if (!q && info.OneChoice()) networks["log_std"] = "";  // PPO on a choice has no deviation

        json policy_json = {
            {"schema_version", PolicySchema(config.algorithm)},
            {"description", plugin::text::Writer::Text(info)},
            {"acting", ActingDescription(config, snapshot.normalizer && snapshot.normalizer->Settings().observations)},
            {"algorithm", RLAlgorithmName(config.algorithm)},
            {"environment",
             {{"key", config.environment_key},
              {"id", info.id},
              {"name", info.name},
              {"settings", config.environment_settings},
              {"copies", config.copies}}},
            {"observation_size", config.observation_size},
            {"discrete_actions", info.OneChoice()},
            {"policy_outputs", config.policy_outputs},
            {"steps", record.steps},
            {"mean_return", std::isfinite(record.mean_return) ? json(record.mean_return) : json(nullptr)},
            {"networks", networks},
        };
        if (!record.reference_json.empty()) policy_json["reference"] = json::parse(record.reference_json);
        if (!record.training_world.empty()) policy_json["training_world"] = record.training_world;
        if (!record.compute_path_json.empty()) {
            const json path_record = json::parse(record.compute_path_json, nullptr, false);
            if (!path_record.is_discarded()) policy_json["compute_path"] = path_record;
        }
        if (snapshot.normalizer) {
            const auto& s = snapshot.normalizer->Settings();
            const auto& stats = snapshot.normalizer->ObservationStats();
            policy_json["normalize"] = {{"observations", s.observations},
                                        {"rewards", s.rewards},
                                        {"clip_observations", s.clip_observations},
                                        {"clip_rewards", s.clip_rewards},
                                        {"gamma", s.gamma},
                                        {"epsilon", s.epsilon},
                                        {"observation_mean", stats.mean},
                                        {"observation_var", stats.var},
                                        {"observation_count", stats.count}};
        }
        json updates = json::array();
        if (q) {
            if (record.reports)
                for (const auto& r : *record.reports) updates.push_back(ReportToJson(r));
            policy_json["reports"] = updates;
        } else {
            if (record.updates)
                for (const auto& u : *record.updates) updates.push_back(UpdateToJson(u));
            policy_json["updates"] = updates;
        }

        ModelManifest manifest;
        manifest.model_name = PathText(path.stem());
        manifest.model_type = std::string(RLAlgorithmName(config.algorithm)) + " policy";
        manifest.model_family = "rl_policy";
        manifest.num_parameters = snapshot.parameters;
        manifest.num_layers = snapshot.layers;
        manifest.has_graph = true;
        manifest.has_rl_policy = true;
        manifest.has_optimizer_state = snapshot.has_optimizers;
        manifest.custom_metadata["rl_algorithm"] = RLAlgorithmName(config.algorithm);
        manifest.custom_metadata["rl_environment"] = info.id;
        manifest.custom_metadata["rl_environment_key"] = config.environment_key;
        manifest.custom_metadata["rl_steps"] = std::to_string(record.steps);
        if (std::isfinite(record.mean_return)) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.1f", record.mean_return);
            manifest.custom_metadata["rl_mean_return"] = text;
        }
        ExportOptions options;
        options.include_graph = true;
        options.include_optimizer_state = true;
        options.include_training_history = false;
        options.compress = false;
        options.rl_policy_json = policy_json.dump(2);
        formats::CyxModelFormat format;
        if (!format.Create(PathText(path), manifest, *record.graph_json, TrainingConfig{}, nullptr, snapshot.weights,
                           snapshot.shapes, &snapshot.optimizers, options, &snapshot.dtypes)) {
            error = "The policy could not be saved: " + format.GetLastError();
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        error = std::string("The policy could not be saved: ") + e.what();
        return false;
    }
}

bool SaveTrainedPolicy(const TrainedPolicy& p, const std::filesystem::path& path, std::string& error) {
    error.clear();
    const bool td3 = p.IsTd3();
    const bool dqn = p.IsDqn();
    const bool q = p.IsOffPolicy();
    const bool networks_present = dqn  ? p.q_target != nullptr
                                  : q  ? p.q1 && p.q2 && p.q1_target && p.q2_target && (!td3 || p.actor_target)
                                       : p.value != nullptr;
    if (!p.policy || !networks_present) {
        error = "There is no trained policy to save.";
        return false;
    }
    if (p.graph_json.empty()) {
        error = "The policy has no graph to save with it.";
        return false;
    }
    PolicySnapshot snapshot;
    if (!SnapshotTrainedPolicy(p, snapshot, error)) return false;
    PolicyRecord record;
    record.config = &p.config;
    record.graph_json = &p.graph_json;
    record.updates = &p.updates;
    record.reports = &p.reports;
    record.compute_path_json = p.compute_path_json;
    record.reference_json = p.reference_json;
    record.training_world = p.training_world;
    record.steps = p.steps;
    record.mean_return = p.mean_return;
    return WritePolicyFile(record, snapshot, path, error);
}

namespace {

// The networks of out's learner, built for its compiled graph on this thread's
// device, with the weights a policy file or a copy of a policy holds
bool NetworksFromWeights(TrainedPolicy& out, const std::map<std::string, std::vector<uint8_t>>& weights,
                         const std::map<std::string, std::vector<int64_t>>& shapes,
                         const std::map<std::string, TensorDType>& dtypes, std::string& error) {
    if (out.IsDqn()) {
        DqnNetworks n;
        if (!BuildDqnNetworks(out.config, n, error)) return false;
        if (!SetWeights(*n.q, "q.", weights, shapes, dtypes, "Q", error) ||
            !SetWeights(*n.q_target, "q_target.", weights, shapes, dtypes, "target Q", error))
            return false;
        out.policy = std::move(n.q);
        out.q_target = std::move(n.q_target);
    } else if (out.IsTd3()) {
        Td3Networks n;
        if (!BuildTd3Networks(out.config, n, error)) return false;
        if (!SetWeights(*n.actor, "actor.", weights, shapes, dtypes, "actor", error) ||
            !SetWeights(*n.actor_target, "actor_target.", weights, shapes, dtypes, "target actor", error) ||
            !SetCriticWeights(n, weights, shapes, dtypes, error))
            return false;
        out.policy = std::move(n.actor);
        out.actor_target = std::move(n.actor_target);
        TakeCritics(n, out);
    } else if (out.IsSac()) {
        SacNetworks n;
        if (!BuildSacNetworks(out.config, n, error)) return false;
        if (!SetWeights(*n.actor, "actor.", weights, shapes, dtypes, "actor", error) ||
            !SetCriticWeights(n, weights, shapes, dtypes, error))
            return false;
        const auto it = weights.find("log_ent_coef");
        if (it == weights.end()) {
            error = "The saved SAC policy has no entropy weight.";
            return false;
        }
        out.log_ent_coef = FromBytes(it->second, shapes.at("log_ent_coef"), dtypes.at("log_ent_coef"));
        out.policy = std::move(n.actor);
        TakeCritics(n, out);
    } else {
        if (!BuildRLNetworks(out.config, out.policy, out.value, error)) return false;
        if (!SetWeights(*out.policy, "policy.", weights, shapes, dtypes, "policy", error) ||
            !SetWeights(*out.value, "value.", weights, shapes, dtypes, "value", error))
            return false;
    }
    if (!out.IsOffPolicy() && !out.config.environment.OneChoice()) {
        const auto it = weights.find("log_std");
        if (it == weights.end()) {
            error = "The saved policy has no log standard deviation.";
            return false;
        }
        out.log_std = FromBytes(it->second, shapes.at("log_std"), dtypes.at("log_std"));
    }
    return true;
}

// device: where the networks are built; none: where the Engine would train
std::unique_ptr<TrainedPolicy> LoadPolicy(const std::filesystem::path& path,
                                          const std::optional<std::pair<DeviceType, int>>& device, std::string& error) {
    error.clear();
    try {
        formats::CyxModelFormat format;
        std::string policy_text;
        if (!format.ExtractRLPolicy(PathText(path), policy_text)) {
            error = format.GetLastError();
            return nullptr;
        }
        const json pj = json::parse(policy_text);
        if (pj.value("schema_version", 0) > kPolicySchema) {
            error = "The policy was saved by a newer CyxWiz (policy schema " +
                    std::to_string(pj.value("schema_version", 0)) + ").";
            return nullptr;
        }
        ModelManifest manifest;
        std::string graph_json;
        TrainingConfig trained;
        std::map<std::string, std::vector<uint8_t>> weights, optimizer_files;
        std::map<std::string, std::vector<int64_t>> shapes;
        std::map<std::string, TensorDType> dtypes;
        ImportOptions import;
        import.load_optimizer_state = true;
        if (!format.Extract(PathText(path), manifest, graph_json, trained, nullptr, weights, shapes, &optimizer_files,
                            import, &dtypes)) {
            error = format.GetLastError();
            return nullptr;
        }

        // The networks come from the graph, compiled as Train compiles it
        GraphDocument document;
        if (!ParseGraphDocument(graph_json, document, error)) {
            error = "The policy's graph could not be read: " + error;
            return nullptr;
        }
        GraphCompiler compiler;
        const auto compiled = compiler.Compile(document.nodes, document.links, true);
        if (!compiled.rl) {
            const auto& env = pj.at("environment");
            std::string why = compiled.error_message;
            for (const auto& issue : compiled.issues)
                if (issue.level == IssueLevel::Error) {
                    why = issue.message;
                    break;
                }
            error = "This policy plays " + env.value("id", std::string{}) + " (" + env.value("key", std::string{}) +
                    "), and its graph does not compile here: " + why;
            return nullptr;
        }
        // Where it acts: the device a run would train on, so a loaded policy
        // and a trained one follow the same choice; built there, so the
        // record and its arrays agree (any thread, with or without a device).
        // The scope opens before the policy exists, so a failed load frees
        // its arrays on their own device.
        DeviceType device_type = DeviceType::CPU;
        int device_id = 0;
        if (device) {
            device_type = device->first;
            device_id = device->second;
        } else {
            const auto route = PreviewRequestedRouteTrainingReadiness();
            const bool on_route = route.route_available && route.authorized;
            if (!on_route)
                spdlog::info("Policy: acts on the CPU ({})",
                             route.message.empty() ? std::string("no training route is chosen") : route.message);
            if (on_route) {
                device_type = route.type;
                device_id = route.device_id;
            }
        }
        const PolicyDeviceScope on_its_device(device_type, device_id);
        auto out = std::make_unique<TrainedPolicy>();
        out->config = *compiled.rl;
        // Which code its Python terms ran is in the policy's record, not in its graph
        if (const auto terms = out->config.environment_settings.find(kEngineTermsSetting);
            terms != out->config.environment_settings.end()) {
            const std::string record =
                pj.at("environment").value("settings", json::object()).value(kEngineTermsSetting, std::string());
            if (StampEngineTerms(record) == StampEngineTerms(terms->second)) terms->second = record;
        }
        out->graph_json = graph_json;
        out->device_type = device_type;
        out->device_id = device_id;
        const std::string saved = pj.value("algorithm", std::string("PPO"));
        if (saved != RLAlgorithmName(out->config.algorithm)) {
            error = "The policy was trained by " + saved + ", but its graph's learner is " +
                    RLAlgorithmName(out->config.algorithm) + ".";
            return nullptr;
        }
        if (!NetworksFromWeights(*out, weights, shapes, dtypes, error)) return nullptr;
        if (pj.contains("normalize")) {
            const auto& n = pj["normalize"];
            VecNormalizeSettings s;
            s.observations = n.value("observations", false);
            s.rewards = n.value("rewards", false);
            s.clip_observations = n.value("clip_observations", 10.0f);
            s.clip_rewards = n.value("clip_rewards", 10.0f);
            s.gamma = n.value("gamma", 0.99f);
            s.epsilon = n.value("epsilon", 1e-8f);
            RunningMeanStd stats(out->config.observation_size);
            stats.mean = n.at("observation_mean").get<std::vector<double>>();
            stats.var = n.at("observation_var").get<std::vector<double>>();
            stats.count = n.at("observation_count").get<double>();
            out->normalizer = std::make_unique<VecNormalize>(1, out->config.observation_size, s);
            if (!out->normalizer->RestoreObservationStats(stats)) {
                error = "The saved observation statistics do not match the environment's " +
                        std::to_string(out->config.observation_size) + " observation values.";
                return nullptr;
            }
        }
        if (!OptimizerStates(optimizer_files, out->optimizers, error)) return nullptr;
        for (const auto& u : pj.value("updates", json::array())) out->updates.push_back(UpdateFromJson(u));
        for (const auto& r : pj.value("reports", json::array())) out->reports.push_back(ReportFromJson(r));
        if (pj.contains("compute_path") && pj["compute_path"].is_object())
            out->compute_path_json = pj["compute_path"].dump();
        if (pj.contains("reference") && pj["reference"].is_object()) out->reference_json = pj["reference"].dump();
        out->training_world = pj.value("training_world", std::string{});
        out->steps = pj.value("steps", int64_t{0});
        out->mean_return = pj.contains("mean_return") && pj["mean_return"].is_number()
                               ? pj["mean_return"].get<float>()
                               : std::numeric_limits<float>::quiet_NaN();
        return out;
    } catch (const std::exception& e) {
        error = "The policy could not be read: " + std::string(e.what());
        return nullptr;
    }
}

}  // namespace

std::unique_ptr<TrainedPolicy> LoadTrainedPolicy(const std::filesystem::path& path, std::string& error) {
    return LoadPolicy(path, std::nullopt, error);
}

std::unique_ptr<TrainedPolicy> PolicyFromSnapshot(const RLTrainingConfiguration& config, std::string graph_json,
                                                  const PolicySnapshot& snapshot, DeviceType device_type, int device_id,
                                                  std::string& error) {
    error.clear();
    try {
        // The scope opens before the policy exists, so a failed build frees its arrays on their own device
        const PolicyDeviceScope on_its_device(device_type, device_id);
        auto out = std::make_unique<TrainedPolicy>();
        out->config = config;
        out->graph_json = std::move(graph_json);
        out->device_type = device_type;
        out->device_id = device_id;
        if (!NetworksFromWeights(*out, snapshot.weights, snapshot.shapes, snapshot.dtypes, error)) return nullptr;
        if (snapshot.normalizer) out->normalizer = std::make_unique<VecNormalize>(*snapshot.normalizer);
        if (!OptimizerStates(snapshot.optimizers, out->optimizers, error)) return nullptr;
        return out;
    } catch (const std::exception& e) {
        error = "The policy could not be built: " + std::string(e.what());
        return nullptr;
    }
}

PpoTrainedState TakePpoState(TrainedPolicy& p) {
    PpoTrainedState state;
    state.policy = std::move(p.policy);
    state.value = std::move(p.value);
    state.log_std = p.log_std;
    state.normalizer = std::move(p.normalizer);
    state.optimizers = std::move(p.optimizers);
    return state;
}

namespace {
// SAC's and TD3's twin critics and their targets, back from a policy
template <class Networks>
void GiveCritics(TrainedPolicy& p, Networks& n) {
    n.q1 = std::move(p.q1);
    n.q2 = std::move(p.q2);
    n.q1_target = std::move(p.q1_target);
    n.q2_target = std::move(p.q2_target);
}
}  // namespace

SacTrainedState TakeSacState(TrainedPolicy& p) {
    SacTrainedState state;
    state.networks.actor = std::move(p.policy);
    GiveCritics(p, state.networks);
    state.log_ent_coef = p.log_ent_coef;
    state.normalizer = std::move(p.normalizer);
    state.optimizers = std::move(p.optimizers);
    return state;
}

Td3TrainedState TakeTd3State(TrainedPolicy& p) {
    Td3TrainedState state;
    state.networks.actor = std::move(p.policy);
    state.networks.actor_target = std::move(p.actor_target);
    GiveCritics(p, state.networks);
    state.normalizer = std::move(p.normalizer);
    state.optimizers = std::move(p.optimizers);
    return state;
}

DqnTrainedState TakeDqnState(TrainedPolicy& p) {
    DqnTrainedState state;
    state.networks.q = std::move(p.policy);
    state.networks.q_target = std::move(p.q_target);
    state.normalizer = std::move(p.normalizer);
    state.optimizers = std::move(p.optimizers);
    return state;
}

std::unique_ptr<TrainedPolicy> LoadTrainedPolicyOn(const std::filesystem::path& path, DeviceType device_type,
                                                   int device_id, std::string& error) {
    return LoadPolicy(path, std::pair<DeviceType, int>{device_type, device_id}, error);
}

}  // namespace cyxwiz::rl
