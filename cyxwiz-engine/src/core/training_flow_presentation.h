#pragma once

// What the node canvas shows while a graph trains (the owner's approved
// mockup, 2026-12-16): lights run forward along the wires of the training
// path, then gradients run back in amber on the wires where layers learn;
// wires off the path stay still. Tags on the wires give the batch shape the
// compile knows, the labels, the loss; one readout under the loss (accuracy
// or the regression figure) or under the RL learner (mean return).
//
// The motion is a steady cycle, not the run's own rate: a model run's cycle
// is 4.4 s (forward, then back), an RL run's 6 s (collecting steps, then
// learning from them). A real run does a hundred batches a second or more,
// too fast to see; the lights show the direction, the tags the run's own
// numbers.
//
// Pure: no ImGui, no globals. BuildFlowGraph runs when the graph, its
// compile or the run's configuration changes; Present once a frame on a
// few live numbers. The canvas draws it (gui/training_flow_canvas).

#include "graph_model.h"
#include "language_training_phase.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace cyxwiz {
struct TrainingConfiguration;
struct RLTrainingConfiguration;
}  // namespace cyxwiz

namespace cyxwiz::training_flow {

enum class RunKind { None, Model, RL, Language };

// What a wire does during a run: still (off the training path), data going
// forward, or data going forward and its gradients coming back.
enum class Motion { Still, Forward, ForwardAndBack };

enum class Readout { None, Accuracy, MeanAbsoluteError, MeanReturn, Concordance, Reward, RankingLoss };

// One wire as the canvas shows it (a collapsed subgraph's wires end on its
// node: the flow follows what is shown).
struct LinkFlow {
    int link_id = -1;
    int from_node = -1;
    int to_node = -1;
    Motion motion = Motion::Still;
    bool labels = false;     // the labels going to a loss: never gradients
    bool loss = false;       // from the loss to the optimizer: carries the loss tag
    bool rewards = false;    // RL: the Environment's rewards and episode ends to the learner
    bool observations = false;  // RL: the Environment's observations to the networks
    bool split_part = false;    // Data Split to the Data Loader: the part the run reads now
    // "56,000 rows", the batch shape "64 x 784", "64 labels", "32 x 46" ...;
    // empty: not known
    std::string tag{};
    // Language workflows show only wires involved in the worker's current phase.
    enum class Route { Other, Input, Policy, Batch, Optimizer, Output, Pairs } route = Route::Other;
};

struct FlowGraph {
    RunKind kind = RunKind::None;  // what the graph trains: a model or a policy
    bool off_policy = false;       // RL: SAC, TD3 or DQN
    std::string learner;           // RL: "PPO", "SAC", "TD3", "DQN"
    std::vector<LinkFlow> links;   // every shown wire, in the order given
    // The nodes the gradients pass back through, from the first layer that
    // learns to the loss or learner: they glow while the gradients come back
    // (the mockup: Dense, ReLU, Dense, Cross Entropy; never Normalize).
    std::vector<int> backward_nodes;
    bool any_gradients = false;    // a wire carries gradients back
    int readout_node = -1;
    Readout readout = Readout::None;
};

// The graph as the canvas shows it. `shown_links`: the wires as drawn
// (DisplaySubgraphLink), with their ids. `config`: the latest compile, or
// null. `rl`: the RL run's configuration (or the compile's), or null.
// `learning_extensions`: extension nodes that are layers with weights.
struct GraphInputs {
    const std::vector<gui::MLNode>* nodes = nullptr;
    const std::vector<gui::NodeLink>* shown_links = nullptr;
    const std::vector<gui::SubgraphData>* subgraphs = nullptr;
    const TrainingConfiguration* config = nullptr;
    const RLTrainingConfiguration* rl = nullptr;
    std::set<int> learning_extensions;
    std::map<int, int64_t> input_rows;  // each loaded Data Input's rows, by node id
};

FlowGraph BuildFlowGraph(const GraphInputs& in);

// The losses the compile trains (its one loss node); every loss node on the
// canvas when there is no compile.
std::vector<int> CompiledLossNodes(const TrainingConfiguration& config);

// ----- Once a frame: the run as it is now -----

enum class RunState { Running, Paused, WaitingForGpu, Preparing };

// A model run's pass: training, or scoring the validation or test part (the
// data goes forward only).
enum class Pass { Train, Validation, Test };

struct RunSnapshot {
    RunKind kind = RunKind::None;  // None: no run, nothing is drawn
    RunState state = RunState::Running;
    Pass pass = Pass::Train;
    // A model run's latest figures (unset: not reported yet)
    std::optional<float> loss;
    std::optional<float> accuracy;             // 0 to 1
    std::optional<float> mean_absolute_error;
    // An RL run, from its reports: a gradient step was made (an off-policy
    // run learns only after its first one), and the mean return
    bool learned = false;
    std::optional<float> mean_return;
    // An RL run's own part now, where it says (PPO: collecting or learning);
    // unset: it does not (SAC, TD3 and DQN learn between steps)
    std::optional<bool> learning;
    language_graph::Phase phase = language_graph::Phase::Preparing;
    std::optional<float> reward;
};

struct Frame {
    language_graph::Phase phase = language_graph::Phase::Preparing;
    bool active = false;     // a run of this graph's kind: draw the flow
    bool moving = false;     // the cycle runs (not paused, waiting or preparing)
    bool gradients = false;  // the backward part shows gradients
    std::string loss_tag;    // "loss 0.0879"
    std::string readout;     // "accuracy 97.43%", "mean return 973.7"
    std::string part_tag;    // "Train part", "Validation part", "Test part"
};

Frame Present(const FlowGraph& graph, const RunSnapshot& run);

// The wire's motion this frame: a backward-capable wire carries data only
// while the run shows no gradients.
Motion EffectiveMotion(const LinkFlow& link, const Frame& frame);

// The wire's text this frame: its tag, the loss on the loss wire, or the
// part the Data Loader reads.
const std::string& TagText(const LinkFlow& link, const Frame& frame);

// One line on what moves on a wire, for its hover ("Data going forward, then
// its gradients coming back"); empty when no run shows.
std::string HoverLine(const FlowGraph& graph, const LinkFlow& link, const Frame& frame);

// ----- The cycle -----

// Canvas units at 100 % zoom; seconds.
inline constexpr float kLightSpeed = 95.0f;   // how fast the lights move
inline constexpr float kLightGap = 30.0f;     // from one light to the next
inline constexpr float kLightLength = 9.0f;   // one light
inline constexpr double kModelCycleSeconds = 4.4;
inline constexpr double kRLCycleSeconds = 6.0;
inline constexpr double kModelForwardShare = 0.55;
inline constexpr double kRLForwardShare = 0.6;

struct Moment {
    bool forward = true;  // the forward part of the cycle (always, without gradients)
    // Where the first light starts along each wire, 0 to kLightGap: lights
    // sit at offset - kLightGap + k * kLightGap from the wire's start.
    float offset = 0.0f;
    int64_t cycle = 0;    // the cycles completed
};

class PhaseFollower;

// The moment `seconds` into the run's clock (it stops while the run holds
// still). With `follower` following the run's own parts, the forward part is
// the run collecting and the backward part the run learning.
Moment MomentAt(RunKind kind, double seconds, bool gradients, const PhaseFollower* follower = nullptr);

// Follows a run's own parts (an RL run collecting, then learning) where
// they last long enough to see; the canvas keeps the steady cycle where they
// change faster (a small environment does several updates a second).
inline constexpr double kMinRealCycleSeconds = 2.0;

class PhaseFollower {
public:
    void Reset() { *this = PhaseFollower(); }
    // The run's part now, at `seconds` on the canvas's clock.
    void Observe(bool learning, double seconds);
    // The run's own cycles (collect, then learn) take long enough to follow.
    bool Follows() const { return cycles_ >= 2 && cycle_seconds_ >= kMinRealCycleSeconds; }
    bool Learning() const { return learning_; }

private:
    bool seen_ = false;
    bool learning_ = false;
    bool collect_seen_ = false;
    double collect_started_ = 0.0;
    double cycle_seconds_ = 0.0;  // smoothed, from one collect start to the next
    int cycles_ = 0;
};

}  // namespace cyxwiz::training_flow
