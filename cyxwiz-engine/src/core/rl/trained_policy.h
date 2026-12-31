#pragma once

// A trained RL policy (TOFIX195 S5; SAC since TOFIX216 S4, TD3 since U4, DQN
// since V4): the networks a run leaves, how to act with them, and their
// .cyxmodel. The package is the ordinary one: the RL graph, the weights (PPO:
// "policy.*", "value.*", "log_std"; SAC: "actor.*", "q1.*", "q2.*",
// "q1_target.*", "q2_target.*", "log_ent_coef"; TD3: those without
// "log_ent_coef", with "actor_target.*"; DQN: "q.*", "q_target.*"), the
// optimizers' states in optimizer/, and rl/policy.json for
// the learner, the environment, the observation statistics and the run's
// reports. Loading rebuilds the networks from the graph, so the environment
// must be available (for a MuJoCo task, its plugin loaded). GUI-free.

#include "../model_format.h"
#include "../rl_graph_compile.h"
#include "policy_parts.h"
#include "ppo_trainer.h"
#include "sac_trainer.h"
#include "td3_trainer.h"
#include "dqn_trainer.h"

#include <cyxwiz/device.h>
#include <cyxwiz/neural_provider.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::rl {

struct TrainedPolicy {
    RLTrainingConfiguration config;  // the compiled graph it was trained from (its learner too)
    std::string graph_json;          // that graph as saved (the package keeps it)
    // PPO: observations -> logits or means. SAC: the actor, observations ->
    // [mean | log std] of the squashed Gaussian. TD3: the actor, observations
    // -> actions in [-1, 1]. DQN: the Q network, observations -> one Q value
    // per choice (the policy picks the highest)
    std::unique_ptr<IExecutableModel> policy;
    std::unique_ptr<IExecutableModel> value;  // PPO: observations -> value
    Tensor log_std;                           // PPO: [actions] of a continuous policy
    // SAC, TD3: the critics and their targets (null for PPO and a preview);
    // SAC's log alpha, TD3's target actor
    std::unique_ptr<IExecutableModel> q1, q2, q1_target, q2_target;
    Tensor log_ent_coef;
    std::unique_ptr<IExecutableModel> actor_target;
    std::unique_ptr<IExecutableModel> q_target;  // DQN: its Q network's target
    std::unique_ptr<VecNormalize> normalizer;  // the observation statistics
    std::map<std::string, OptimizerState> optimizers;
    std::vector<PpoUpdateMetrics> updates;         // PPO's run
    std::vector<OffPolicyUpdateMetrics> reports;   // SAC's, TD3's or DQN's run
    // The ArrayFire device its networks live on: playback acts there
    DeviceType device_type = DeviceType::CPU;
    int device_id = 0;
    bool IsSac() const { return config.algorithm == RLAlgorithm::SAC; }
    bool IsTd3() const { return config.algorithm == RLAlgorithm::TD3; }
    bool IsDqn() const { return config.algorithm == RLAlgorithm::DQN; }
    bool IsOffPolicy() const { return cyxwiz::IsOffPolicy(config.algorithm); }
    // The run's compute path record as JSON (compute_path_record.h): per part,
    // the path expected on the device, the path planned and what ran. Kept
    // with the saved policy as its provenance; empty when not recorded (a
    // policy saved before the record existed).
    std::string compute_path_json;
    // Saved only for this snapshot. Resuming training must not reuse its scores.
    std::string reference_json;
    std::string training_world;
    // Steps trained and the last mean return of 100 episodes
    int64_t steps = 0;
    float mean_return = std::numeric_limits<float>::quiet_NaN();
    // Held while the networks are used: playback acts on its worker while
    // Save runs on the GUI thread, and a forward pass changes the layers'
    // caches and the weights' device layout (PolicyActions, SaveTrainedPolicy)
    mutable std::mutex in_use;
};

// ArrayFire arrays belong to the backend that made them: work on a policy's
// networks happens on its device, whatever this thread was on; the thread's
// device comes back after (and nothing changes when it already matches).
// The policy's device is also the provider target of the work done in the
// scope (ScopedNeuralRunTarget). Throws when the device does not start.
class PolicyDeviceScope {
public:
    explicit PolicyDeviceScope(const TrainedPolicy& p);
    PolicyDeviceScope(DeviceType type, int id);
    ~PolicyDeviceScope();
    PolicyDeviceScope(const PolicyDeviceScope&) = delete;
    PolicyDeviceScope& operator=(const PolicyDeviceScope&) = delete;

private:
    ScopedNeuralRunTarget target_;
    std::optional<std::pair<DeviceType, int>> previous_;
    bool switched_ = false;
};

// The two networks of a compiled RL graph: its layers plus each head's output
// layer, initialised as Stable-Baselines3 does (from the current ArrayFire
// random engine). Null with the reason when a network cannot be built.
bool BuildRLNetworks(const RLTrainingConfiguration& config, std::unique_ptr<IExecutableModel>& policy,
                     std::unique_ptr<IExecutableModel>& value, std::string& error);

// The policy network alone, made the same way (a training preview's own
// copy, which plays and never trains). Null with the reason.
std::unique_ptr<IExecutableModel> BuildRLPolicyNetwork(const RLTrainingConfiguration& config, std::string& error);

// SAC's networks for a compiled SAC graph (TOFIX216): the actor (the policy
// layers plus an output layer of 2 x actions, mean then log std), two critics
// (the Q layers on [observation | action] plus a one-value output) and their
// targets, initialised as PyTorch's nn.Linear (SB3's SAC keeps that) from the
// current ArrayFire random engine. False with the reason.
bool BuildSacNetworks(const RLTrainingConfiguration& config, SacNetworks& networks, std::string& error);
// SAC's actor alone, made the same way (a training preview's own copy). Null with the reason.
std::unique_ptr<IExecutableModel> BuildSacActorNetwork(const RLTrainingConfiguration& config, std::string& error);

// TD3's networks for a compiled TD3 graph (TOFIX216 TD3): the actor (the
// policy layers plus an output layer of the actions and tanh) and its
// target, two critics (as SAC's) and their targets, initialised as
// PyTorch's nn.Linear (SB3's TD3 keeps that). False with the reason.
bool BuildTd3Networks(const RLTrainingConfiguration& config, Td3Networks& networks, std::string& error);
// TD3's actor alone, made the same way (a training preview's own copy). Null with the reason.
std::unique_ptr<IExecutableModel> BuildTd3ActorNetwork(const RLTrainingConfiguration& config, std::string& error);

// DQN's networks for a compiled DQN graph (TOFIX216 DQN): the Q network (the
// Q layers on the observation plus an output layer of one value per choice)
// and its target, initialised as PyTorch's nn.Linear (SB3's DQN keeps that).
// False with the reason.
bool BuildDqnNetworks(const RLTrainingConfiguration& config, DqnNetworks& networks, std::string& error);
// DQN's Q network alone, made the same way (a training preview's own copy). Null with the reason.
std::unique_ptr<IExecutableModel> BuildDqnQNetwork(const RLTrainingConfiguration& config, std::string& error);

// What a trained run leaves (PpoTrainer::TakeTrained), with its graph and updates.
std::unique_ptr<TrainedPolicy> MakeTrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                 PpoTrainedState state, std::vector<PpoUpdateMetrics> updates);
// What a SAC run leaves (SacTrainer::TakeTrained), with its graph and reports.
std::unique_ptr<TrainedPolicy> MakeSacTrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                    SacTrainedState state, std::vector<OffPolicyUpdateMetrics> reports);
// What a TD3 run leaves (Td3Trainer::TakeTrained), with its graph and reports.
std::unique_ptr<TrainedPolicy> MakeTd3TrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                    Td3TrainedState state, std::vector<OffPolicyUpdateMetrics> reports);
// What a DQN run leaves (DqnTrainer::TakeTrained), with its graph and reports.
std::unique_ptr<TrainedPolicy> MakeDqnTrainedPolicy(const RLTrainingConfiguration& config, std::string graph_json,
                                                    DqnTrainedState state, std::vector<OffPolicyUpdateMetrics> reports);
// The other way, for a run that goes on from a policy file: the learner's
// state out of a loaded policy, which keeps its graph and reports and no
// networks (the trainer gets them; ContinueFrom gets the rest).
PpoTrainedState TakePpoState(TrainedPolicy& policy);
SacTrainedState TakeSacState(TrainedPolicy& policy);
Td3TrainedState TakeTd3State(TrainedPolicy& policy);
DqnTrainedState TakeDqnState(TrainedPolicy& policy);

// One action per row of `observations` (rows x observation size, raw from the
// environment; normalised here when the policy was trained so). best: the most
// likely action (a discrete policy's argmax, a Gaussian's mean, SAC's
// tanh(mean), TD3's own action, DQN's highest Q); otherwise sampled as in
// training (TD3: its exploration noise; DQN: random choices at the run's final
// epsilon, one draw for all the rows as SB3's predict). Continuous actions are
// clipped to the bounds (SAC's and
// TD3's are scaled from [-1, 1] to them, as in training).
std::vector<float> PolicyActions(TrainedPolicy& policy, const std::vector<float>& observations, size_t rows, bool best,
                                 uint64_t seed);

// Why `policy` does not fit the compiled graph `graph` (another environment,
// another learner, or other layers), or empty when it fits.
std::string PolicyMismatch(const TrainedPolicy& policy, const RLTrainingConfiguration& graph);

bool SaveTrainedPolicy(const TrainedPolicy& policy, const std::filesystem::path& path, std::string& error);

// A policy file in two parts, for a run that saves itself while it trains: the
// thread that trains copies its numbers to host memory (SnapshotPolicy, between
// two updates, on the networks' device), and another thread writes the file
// (WritePolicyFile), with the graph and the run so far.
struct PolicySnapshot {
    std::map<std::string, std::vector<uint8_t>> weights;  // "<network>.<parameter>", and each loose tensor
    std::map<std::string, std::vector<int64_t>> shapes;
    std::map<std::string, TensorDType> dtypes;
    std::vector<std::string> networks, tensors;              // their names
    std::map<std::string, std::vector<uint8_t>> optimizers;  // the optimizers' files
    bool has_optimizers = false;
    std::optional<VecNormalize> normalizer;
    uint64_t parameters = 0;
    int layers = 0;
};
// False with the reason: a tensor of a type a .cyxmodel cannot hold
bool SnapshotPolicy(const PolicyParts& parts, PolicySnapshot& out, std::string& error);
// The same for a policy that is not being trained (any thread; its networks
// are held only while their numbers are copied)
bool SnapshotTrainedPolicy(const TrainedPolicy& policy, PolicySnapshot& out, std::string& error);
// The copy without the optimizers' states (a run's best policy keeps none)
PolicySnapshot WithoutOptimizers(PolicySnapshot snapshot);
// A policy to play from a copy: the learner's networks built for `config` on
// the device given, with the copy's weights, statistics and optimizers. The
// run's reports, steps and mean return are the caller's to set. Null with the
// reason.
std::unique_ptr<TrainedPolicy> PolicyFromSnapshot(const RLTrainingConfiguration& config, std::string graph_json,
                                                  const PolicySnapshot& snapshot, DeviceType device_type, int device_id,
                                                  std::string& error);

// The rest of the file. The pointers are read during WritePolicyFile only.
struct PolicyRecord {
    const RLTrainingConfiguration* config = nullptr;
    const std::string* graph_json = nullptr;
    const std::vector<PpoUpdateMetrics>* updates = nullptr;         // PPO's run so far
    const std::vector<OffPolicyUpdateMetrics>* reports = nullptr;   // SAC's, TD3's or DQN's
    std::string compute_path_json;  // TrainedPolicy::compute_path_json
    std::string reference_json;
    std::string training_world;
    int64_t steps = 0;
    float mean_return = std::numeric_limits<float>::quiet_NaN();
};
bool WritePolicyFile(const PolicyRecord& record, const PolicySnapshot& snapshot, const std::filesystem::path& path,
                     std::string& error);
// Null with the reason: not an RL policy, the environment is not available,
// or the graph's networks differ from the saved weights. The networks are
// built on the device the Engine would train on (the route chosen in
// Preferences > Devices when it may train, else the qualified CPU route), and
// the policy records it.
std::unique_ptr<TrainedPolicy> LoadTrainedPolicy(const std::filesystem::path& path, std::string& error);
// The same with the networks built on a device of the caller's choice (a run
// that goes on builds them where it trains)
std::unique_ptr<TrainedPolicy> LoadTrainedPolicyOn(const std::filesystem::path& path, DeviceType device_type,
                                                   int device_id, std::string& error);

}  // namespace cyxwiz::rl
