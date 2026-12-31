// The node canvas during a run (core/training_flow_presentation): which wires
// carry data forward and gradients back, the tags, the readout and the cycle.
#include "../src/core/training_flow_presentation.h"
#include "../src/core/studio_hover.h"

#include "../src/core/graph_compiler.h"
#include "../src/core/rl_graph_compile.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using cyxwiz::training_flow::BuildFlowGraph;
using cyxwiz::training_flow::FlowGraph;
using cyxwiz::training_flow::GraphInputs;
using cyxwiz::training_flow::LinkFlow;
using cyxwiz::training_flow::Motion;
using cyxwiz::training_flow::Readout;
using cyxwiz::training_flow::RunKind;
using cyxwiz::training_flow::RunSnapshot;
using cyxwiz::training_flow::RunState;
using gui::MLNode;
using gui::NodeLink;
using gui::NodeType;
using gui::PinType;

int g_checks = 0;

void Check(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

// Pins: inputs id * 10 + k, outputs id * 10 + 5 + k.
MLNode Node(int id, NodeType type, std::vector<PinType> ins, std::vector<PinType> outs) {
    MLNode node{};
    node.id = id;
    node.type = type;
    node.name = "node " + std::to_string(id);
    for (size_t k = 0; k < ins.size(); ++k) node.inputs.push_back({id * 10 + static_cast<int>(k), ins[k], "", true});
    for (size_t k = 0; k < outs.size(); ++k)
        node.outputs.push_back({id * 10 + 5 + static_cast<int>(k), outs[k], "", false});
    return node;
}

NodeLink Wire(int id, int from, int from_out, int to, int to_in) {
    return {id, from, from * 10 + 5 + from_out, to, to * 10 + to_in};
}

const LinkFlow& FlowOf(const FlowGraph& graph, int link_id) {
    for (const auto& link : graph.links)
        if (link.link_id == link_id) return link;
    std::cerr << "FAIL: no wire " << link_id << "\n";
    std::exit(1);
}

// The node glows while the gradients come back.
bool Glows(const FlowGraph& graph, int node_id) {
    for (int id : graph.backward_nodes)
        if (id == node_id) return true;
    return false;
}

using P = PinType;

// The mockup's MNIST graph: Data Input -> Data Split -> Data Loader ->
// Normalize -> Dense -> ReLU -> Dense -> Cross Entropy -> Adam, the labels
// from the Data Loader to the loss; an Output off the path and a scheduler on
// the optimizer.
std::vector<MLNode> MnistNodes() {
    return {
        Node(1, NodeType::DataInput, {}, {P::Dataset}),
        Node(2, NodeType::DataSplit, {P::Dataset}, {P::Dataset}),
        Node(3, NodeType::DataLoader, {P::Dataset}, {P::Tensor, P::Labels}),
        Node(4, NodeType::Normalize, {P::Tensor}, {P::Tensor}),
        Node(5, NodeType::Dense, {P::Tensor}, {P::Tensor}),
        Node(6, NodeType::ReLU, {P::Tensor}, {P::Tensor}),
        Node(7, NodeType::Dense, {P::Tensor}, {P::Tensor}),
        Node(8, NodeType::CrossEntropyLoss, {P::Tensor, P::Labels}, {P::Loss}),
        Node(9, NodeType::Adam, {P::Loss}, {}),
        Node(10, NodeType::Output, {P::Tensor}, {}),
        Node(11, NodeType::StepLR, {}, {P::Parameters}),
    };
}

std::vector<NodeLink> MnistLinks() {
    return {
        Wire(101, 1, 0, 2, 0), Wire(102, 2, 0, 3, 0), Wire(103, 3, 0, 4, 0), Wire(104, 4, 0, 5, 0),
        Wire(105, 5, 0, 6, 0), Wire(106, 6, 0, 7, 0), Wire(107, 7, 0, 8, 0), Wire(108, 3, 1, 8, 1),
        Wire(109, 8, 0, 9, 0), Wire(110, 7, 0, 10, 0), Wire(111, 11, 0, 9, 0),
    };
}

cyxwiz::CompiledLayer Layer(NodeType type, int node, std::vector<size_t> in, std::vector<size_t> out) {
    cyxwiz::CompiledLayer layer;
    layer.type = type;
    layer.node_id = node;
    layer.input_shape = std::move(in);
    layer.output_shape = std::move(out);
    return layer;
}

cyxwiz::TrainingConfiguration MnistCompile() {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.batch_size = 64;
    config.layers = {Layer(NodeType::Dense, 5, {784}, {128}), Layer(NodeType::ReLU, 6, {128}, {128}),
                     Layer(NodeType::Dense, 7, {128}, {10})};
    config.input_shape = {784};
    config.loss_node_id = 8;
    config.loss_type = NodeType::CrossEntropyLoss;
    config.optimizer_node_id = 9;
    return config;
}

FlowGraph Build(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                const cyxwiz::TrainingConfiguration* config, const std::vector<gui::SubgraphData>* subgraphs = nullptr,
                const cyxwiz::RLTrainingConfiguration* rl = nullptr) {
    GraphInputs in;
    in.nodes = &nodes;
    in.shown_links = &links;
    in.subgraphs = subgraphs;
    in.config = config;
    in.rl = rl;
    return BuildFlowGraph(in);
}

RunSnapshot ModelRun() {
    RunSnapshot run;
    run.kind = RunKind::Model;
    run.loss = 0.0879f;
    run.accuracy = 0.9743f;
    return run;
}

void TestModelPath() {
    const auto nodes = MnistNodes();
    const auto links = MnistLinks();
    const auto config = MnistCompile();
    const FlowGraph graph = Build(nodes, links, &config);
    Check(graph.kind == RunKind::Model, "a graph with a loss trains a model");
    for (int id : {101, 102, 103, 104})
        Check(FlowOf(graph, id).motion == Motion::Forward, "the data wires before the first layer carry data forward only");
    Check(FlowOf(graph, 104).motion == Motion::Forward, "Normalize -> Dense never carries gradients");
    for (int id : {105, 106, 107})
        Check(FlowOf(graph, id).motion == Motion::ForwardAndBack, "wires after a learning layer carry gradients back");
    Check(FlowOf(graph, 108).labels && FlowOf(graph, 108).motion == Motion::Forward, "the labels wire never carries gradients");
    Check(FlowOf(graph, 109).loss && FlowOf(graph, 109).motion == Motion::Forward, "the loss goes to the optimizer forward");
    Check(FlowOf(graph, 110).motion == Motion::Still, "a wire off the training path stays still");
    Check(FlowOf(graph, 111).motion == Motion::Still, "a scheduler on the optimizer is not on the path");
    Check(graph.any_gradients, "the graph has gradient wires");
    Check(Glows(graph, 5) && Glows(graph, 6) && Glows(graph, 7) && Glows(graph, 8) && !Glows(graph, 4) &&
              !Glows(graph, 3) && !Glows(graph, 9) && graph.backward_nodes.size() == 4,
          "the gradients pass back through Dense, ReLU, Dense and the loss; not Normalize, not the optimizer");
    Check(graph.readout_node == 8 && graph.readout == Readout::Accuracy, "the readout sits under the loss: accuracy");
}

void TestTags() {
    auto nodes = MnistNodes();
    const auto links = MnistLinks();
    const auto config = MnistCompile();
    FlowGraph graph = Build(nodes, links, &config);
    Check(FlowOf(graph, 101).tag.empty(), "a Data Input not loaded yet: its rows are not known, no tag");
    GraphInputs loaded;
    loaded.nodes = &nodes;
    loaded.shown_links = &links;
    loaded.config = &config;
    loaded.input_rows[nodes[0].id] = 56000;
    graph = BuildFlowGraph(loaded);
    Check(FlowOf(graph, 101).tag == "56,000 rows", "the rows of the dataset the Data Input loaded");
    Check(FlowOf(graph, 102).split_part && FlowOf(graph, 102).tag.empty(), "the Data Split to the Loader: a part");
    Check(FlowOf(graph, 103).tag == "64 x 784",
          "before the first layer: the batch the compile feeds the model, the first layer taking it as it is");
    Check(FlowOf(graph, 104).tag == "64 x 784", "into the first Dense: its input batch, in the mockup's words");
    Check(FlowOf(graph, 105).tag == "64 x 128", "out of a layer: its output batch");
    Check(FlowOf(graph, 106).tag == "64 x 128", "ReLU -> Dense");
    Check(FlowOf(graph, 107).tag == "64 x 10", "the logits");
    Check(FlowOf(graph, 108).tag == "64 labels", "the labels wire: the batch's labels");
    Check(FlowOf(graph, 109).tag.empty(), "the loss wire's tag is the run's loss, each frame");
    Check(FlowOf(graph, 110).tag.empty(), "a still wire has no tag");

    auto frame = cyxwiz::training_flow::Present(graph, ModelRun());
    Check(frame.active && frame.moving && frame.gradients, "a running model run moves, with gradients");
    Check(cyxwiz::training_flow::TagText(FlowOf(graph, 109), frame) == "loss 0.0879", "the loss tag is the run's loss");
    Check(cyxwiz::training_flow::TagText(FlowOf(graph, 102), frame) == "Train part", "training reads the Train part");
    RunSnapshot validating = ModelRun();
    validating.pass = cyxwiz::training_flow::Pass::Validation;
    Check(cyxwiz::training_flow::TagText(FlowOf(graph, 102), cyxwiz::training_flow::Present(graph, validating)) ==
              "Validation part",
          "validating reads the Validation part");
    validating.pass = cyxwiz::training_flow::Pass::Test;
    Check(cyxwiz::training_flow::TagText(FlowOf(graph, 102), cyxwiz::training_flow::Present(graph, validating)) ==
              "Test part",
          "testing reads the Test part");

    // A step that changes the shape before the first layer: unknown there.
    auto reshaped = config;
    reshaped.layers[0].input_shape = {28, 28};
    const FlowGraph changed = Build(nodes, links, &reshaped);
    Check(FlowOf(changed, 103).tag.empty(), "the first layer takes another shape: no tag before it");
    Check(frame.readout == "accuracy 97.43%", "the readout is the run's accuracy");
    RunSnapshot early = ModelRun();
    early.loss.reset();
    early.accuracy.reset();
    frame = cyxwiz::training_flow::Present(graph, early);
    Check(frame.loss_tag.empty() && frame.readout.empty(), "nothing reported yet: no loss tag, no readout");

    // Without a compile: the path and motion come from the canvas; no shapes.
    const FlowGraph bare = Build(nodes, links, nullptr);
    Check(bare.kind == RunKind::Model && FlowOf(bare, 105).motion == Motion::ForwardAndBack &&
              FlowOf(bare, 104).motion == Motion::Forward && FlowOf(bare, 110).motion == Motion::Still,
          "a graph without a compile still has its path");
    for (const auto& link : bare.links) Check(link.tag.empty(), "no compile: no tags");
    Check(bare.readout == Readout::Accuracy && bare.readout_node == 8, "the loss node's type gives the readout");

    // A regression loss: the Dashboard's figure.
    auto regression_nodes = nodes;
    regression_nodes[7] = Node(8, NodeType::MSELoss, {P::Tensor, P::Labels}, {P::Loss});
    auto regression_config = config;
    regression_config.loss_type = NodeType::MSELoss;
    const FlowGraph regression = Build(regression_nodes, links, &regression_config);
    Check(regression.readout == Readout::MeanAbsoluteError, "a regression loss reads its mean absolute error");
    RunSnapshot run = ModelRun();
    run.mean_absolute_error = 0.125f;
    Check(cyxwiz::training_flow::Present(regression, run).readout == "mean absolute error 0.125",
          "the regression figure as the Dashboard writes it");

    auto risk_nodes = nodes;
    risk_nodes[7] = Node(8, NodeType::CoxLoss, {P::Tensor, P::Labels}, {P::Loss});
    auto risk_config = config;
    risk_config.loss_type = NodeType::CoxLoss;
    for (const auto& flow : {Build(risk_nodes, links, &risk_config), Build(risk_nodes, links, nullptr)}) {
        Check(cyxwiz::training_flow::Present(flow, run).readout == "C-index after pass",
              "a time-to-event objective never shows a batch accuracy");
    }

    auto extension_config = config;
    extension_config.loss_extension_type_id = "test.loss";
    const FlowGraph extension = Build(MnistNodes(), links, &extension_config);
    Check(extension.readout == Readout::None && extension.readout_node < 0, "an extension loss has no readout");
}

void TestFrozen() {
    auto nodes = MnistNodes();
    nodes[4].parameters["frozen"] = "true";  // the first Dense
    const auto links = MnistLinks();
    FlowGraph graph = Build(nodes, links, nullptr);
    Check(FlowOf(graph, 105).motion == Motion::Forward && FlowOf(graph, 106).motion == Motion::Forward,
          "after a frozen layer, no gradients until a layer that learns");
    Check(FlowOf(graph, 107).motion == Motion::ForwardAndBack, "the head still learns");
    Check(!Glows(graph, 5) && !Glows(graph, 6) && Glows(graph, 7) && Glows(graph, 8),
          "a frozen layer and what lies between it and the next layer that learns do not glow");

    nodes[6].parameters["frozen"] = "true";  // the second Dense too
    graph = Build(nodes, links, nullptr);
    Check(!graph.any_gradients && graph.backward_nodes.empty(), "a frozen model has no gradient wires");
    const auto frame = cyxwiz::training_flow::Present(graph, ModelRun());
    Check(frame.active && !frame.gradients, "nothing learns: no backward part");
    Check(cyxwiz::training_flow::MomentAt(RunKind::Model, 3.5, frame.gradients).forward,
          "without gradients the cycle is forward only");
}

void TestTwoLosses() {
    auto nodes = MnistNodes();
    nodes.push_back(Node(12, NodeType::MSELoss, {P::Tensor, P::Labels}, {P::Loss}));
    auto links = MnistLinks();
    links.push_back(Wire(112, 7, 0, 12, 0));
    links.push_back(Wire(113, 3, 1, 12, 1));
    links.push_back(Wire(114, 12, 0, 9, 0));

    const FlowGraph bare = Build(nodes, links, nullptr);
    Check(FlowOf(bare, 112).motion == Motion::ForwardAndBack && FlowOf(bare, 107).motion == Motion::ForwardAndBack,
          "no compile: both losses train the layers before them");
    Check(FlowOf(bare, 113).labels && FlowOf(bare, 113).motion == Motion::Forward, "each loss's labels go forward");
    Check(!FlowOf(bare, 109).loss && !FlowOf(bare, 114).loss, "two losses: the run's loss is their total, no wire names it");
    Check(bare.readout == Readout::None && bare.readout_node < 0, "two losses: no readout under either");

    const auto config = MnistCompile();  // the compile trains the Cross Entropy
    const FlowGraph compiled = Build(nodes, links, &config);
    Check(FlowOf(compiled, 112).motion == Motion::Still && FlowOf(compiled, 113).motion == Motion::Still,
          "the loss the compile does not train is off the path");
    Check(FlowOf(compiled, 109).loss && compiled.readout_node == 8, "the compiled loss carries the loss tag and readout");
}

void TestStates() {
    const auto nodes = MnistNodes();
    const auto links = MnistLinks();
    const FlowGraph graph = Build(nodes, links, nullptr);
    RunSnapshot run = ModelRun();
    for (RunState state : {RunState::Paused, RunState::WaitingForGpu, RunState::Preparing}) {
        run.state = state;
        const auto frame = cyxwiz::training_flow::Present(graph, run);
        Check(frame.active && !frame.moving, "paused, waiting for the GPU or preparing: everything holds still");
    }
    run.state = RunState::Running;
    run.pass = cyxwiz::training_flow::Pass::Validation;
    const auto evaluating = cyxwiz::training_flow::Present(graph, run);
    Check(evaluating.moving && !evaluating.gradients, "validating or testing: data forward only");
    Check(cyxwiz::training_flow::EffectiveMotion(FlowOf(graph, 105), evaluating) == Motion::Forward,
          "a gradient wire carries data only while the run evaluates");
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 105), evaluating) == "Data going forward",
          "its hover says so");

    RunSnapshot none;
    const auto idle = cyxwiz::training_flow::Present(graph, none);
    Check(!idle.active && cyxwiz::training_flow::EffectiveMotion(FlowOf(graph, 105), idle) == Motion::Still &&
              cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 105), idle).empty(),
          "no run: nothing moves and the hover adds nothing");
    RunSnapshot rl_run;
    rl_run.kind = RunKind::RL;
    Check(!cyxwiz::training_flow::Present(graph, rl_run).active, "an RL run does not animate a model graph");

    const auto frame = cyxwiz::training_flow::Present(graph, ModelRun());
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 105), frame) ==
              "Data going forward, then its gradients coming back",
          "a gradient wire's hover");
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 108), frame) == "Labels going forward to the loss",
          "the labels wire's hover");
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 109), frame) == "The loss going to the optimizer",
          "the loss wire's hover");
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 110), frame).rfind("Nothing moves here", 0) == 0,
          "a still wire's hover");
}

// Environment -> Dense -> Tanh -> Policy Head -> learner, Environment ->
// Dense -> Value Head (or Q Head) -> learner, and the Environment's copies
// (rewards, episode ends) to the learner.
std::vector<MLNode> RLNodes(NodeType learner, NodeType second_head) {
    return {
        Node(1, NodeType::RLEnvironment, {}, {P::Tensor, P::Environment}),
        Node(2, NodeType::Dense, {P::Tensor}, {P::Tensor}),
        Node(3, NodeType::Tanh, {P::Tensor}, {P::Tensor}),
        Node(4, NodeType::PolicyHead, {P::Tensor}, {P::Tensor}),
        Node(5, learner, {P::Tensor, P::Tensor, P::Environment}, {}),
        Node(6, NodeType::Dense, {P::Tensor}, {P::Tensor}),
        Node(7, second_head, {P::Tensor}, {P::Tensor}),
    };
}

std::vector<NodeLink> RLLinks() {
    return {Wire(201, 1, 0, 2, 0), Wire(202, 2, 0, 3, 0), Wire(203, 3, 0, 4, 0), Wire(204, 4, 0, 5, 0),
            Wire(205, 1, 0, 6, 0), Wire(206, 6, 0, 7, 0), Wire(207, 7, 0, 5, 1), Wire(208, 1, 1, 5, 2)};
}

cyxwiz::RLTrainingConfiguration RLCompile(cyxwiz::RLAlgorithm algorithm, NodeType second_head) {
    cyxwiz::RLTrainingConfiguration rl;
    rl.algorithm = algorithm;
    rl.copies = 32;
    rl.observation_size = 46;
    rl.policy_outputs = 12;
    rl.environment_node_id = 1;
    rl.policy_head_node_id = 4;
    (second_head == NodeType::ValueHead ? rl.value_head_node_id : rl.q_head_node_id) = 7;
    rl.learner_node_id = 5;
    return rl;
}

void TestPpo() {
    const auto nodes = RLNodes(NodeType::PPO, NodeType::ValueHead);
    const auto links = RLLinks();
    const auto rl = RLCompile(cyxwiz::RLAlgorithm::PPO, NodeType::ValueHead);
    const FlowGraph graph = Build(nodes, links, nullptr, nullptr, &rl);
    Check(graph.kind == RunKind::RL && graph.learner == "PPO" && !graph.off_policy, "a PPO graph");
    Check(FlowOf(graph, 201).motion == Motion::Forward && FlowOf(graph, 205).motion == Motion::Forward,
          "observations go forward: nothing learns before the Environment");
    for (int id : {202, 203, 204, 206, 207})
        Check(FlowOf(graph, id).motion == Motion::ForwardAndBack, "the networks' wires carry gradients back");
    Check(FlowOf(graph, 208).motion == Motion::Forward && FlowOf(graph, 208).rewards, "rewards go to PPO, forward");
    Check(FlowOf(graph, 201).tag == "32 x 46" && FlowOf(graph, 205).tag == "32 x 46", "copies x observation");
    Check(FlowOf(graph, 204).tag == "12 actions" && FlowOf(graph, 207).tag == "state value", "the heads' tags");
    Check(FlowOf(graph, 208).tag == "rewards, episode ends", "the Environment's wire to PPO");
    Check(FlowOf(graph, 202).tag.empty(), "the hidden layers' wires have no tag");
    for (int id : {2, 3, 4, 5, 6, 7}) Check(Glows(graph, id), "the networks, their heads and PPO glow");
    Check(!Glows(graph, 1), "the Environment does not");
    Check(graph.readout_node == 5 && graph.readout == Readout::MeanReturn, "the mean return under PPO");

    RunSnapshot run;
    run.kind = RunKind::RL;
    auto frame = cyxwiz::training_flow::Present(graph, run);
    Check(frame.active && frame.gradients && frame.readout.empty(), "PPO collects, then learns; no return before one is reported");
    run.mean_return = 973.66f;
    frame = cyxwiz::training_flow::Present(graph, run);
    Check(frame.readout == "mean return 973.7", "the mean return as the RL dashboard rounds it");
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 201), frame) == "Observations going forward",
          "an observation wire's hover");
    Check(cyxwiz::training_flow::HoverLine(graph, FlowOf(graph, 208), frame) == "Rewards and episode ends going to PPO",
          "the rewards wire's hover");
    RunSnapshot model;
    model.kind = RunKind::Model;
    Check(!cyxwiz::training_flow::Present(graph, model).active, "a model run does not animate an RL graph");
}

void TestOffPolicy() {
    const auto nodes = RLNodes(NodeType::SAC, NodeType::QHead);
    const auto links = RLLinks();
    const auto rl = RLCompile(cyxwiz::RLAlgorithm::SAC, NodeType::QHead);
    const FlowGraph graph = Build(nodes, links, nullptr, nullptr, &rl);
    Check(graph.learner == "SAC" && graph.off_policy, "a SAC graph is off-policy");
    Check(FlowOf(graph, 207).tag == "action value", "SAC's Q head gives the value of an action");
    RunSnapshot run;
    run.kind = RunKind::RL;
    auto frame = cyxwiz::training_flow::Present(graph, run);
    Check(frame.active && frame.moving && !frame.gradients, "before its first gradient step SAC only collects");
    Check(cyxwiz::training_flow::EffectiveMotion(FlowOf(graph, 202), frame) == Motion::Forward, "so no wire turns amber");
    run.learned = true;
    frame = cyxwiz::training_flow::Present(graph, run);
    Check(frame.gradients, "after its first gradient step it learns in the cycle");

    // DQN: no Policy Head; its Q head gives one value per choice.
    std::vector<MLNode> dqn_nodes = {Node(1, NodeType::RLEnvironment, {}, {P::Tensor, P::Environment}),
                                     Node(6, NodeType::Dense, {P::Tensor}, {P::Tensor}),
                                     Node(7, NodeType::QHead, {P::Tensor}, {P::Tensor}),
                                     Node(5, NodeType::DQN, {P::Tensor, P::Environment}, {})};
    std::vector<NodeLink> dqn_links = {Wire(205, 1, 0, 6, 0), Wire(206, 6, 0, 7, 0), Wire(207, 7, 0, 5, 0),
                                       Wire(208, 1, 1, 5, 1)};
    auto dqn_rl = RLCompile(cyxwiz::RLAlgorithm::DQN, NodeType::QHead);
    dqn_rl.policy_head_node_id = -1;
    dqn_rl.policy_outputs = 4;
    const FlowGraph dqn = Build(dqn_nodes, dqn_links, nullptr, nullptr, &dqn_rl);
    Check(dqn.off_policy && FlowOf(dqn, 207).tag == "4 action values", "DQN: a value per choice of action");
}

void TestCycle() {
    using cyxwiz::training_flow::MomentAt;
    Check(MomentAt(RunKind::Model, 0.0, true).forward && MomentAt(RunKind::Model, 2.41, true).forward,
          "a model cycle starts forward (55 % of 4.4 s)");
    Check(!MomentAt(RunKind::Model, 2.43, true).forward && !MomentAt(RunKind::Model, 4.39, true).forward,
          "then the gradients come back");
    const auto next = MomentAt(RunKind::Model, 4.5, true);
    Check(next.forward && next.cycle == 1, "and the next cycle starts forward");
    Check(MomentAt(RunKind::RL, 3.59, true).forward && !MomentAt(RunKind::RL, 3.61, true).forward &&
              MomentAt(RunKind::RL, 6.01, true).cycle == 1,
          "an RL cycle: 60 % of 6 s collecting, then learning");
    Check(MomentAt(RunKind::Model, 3.0, false).forward, "without gradients only forward");
    const float forward = MomentAt(RunKind::Model, 0.1, true).offset;
    Check(std::abs(forward - 9.5f) < 1e-3f, "lights move 95 units a second");
    const float later = MomentAt(RunKind::Model, 0.2, true).offset;
    Check(std::abs(later - 19.0f) < 1e-3f, "forward: the lights move away from the wire's start");
    const float back = MomentAt(RunKind::Model, 3.0, true).offset;
    const float back_later = MomentAt(RunKind::Model, 3.1, true).offset;
    Check(std::abs(std::fmod(back - back_later + 30.0f, 30.0f) - 9.5f) < 1e-2f,
          "backward: the lights move toward the wire's start");
    // An RL run's own parts: followed when a collect and a learn take long
    // enough to see, else the steady cycle.
    cyxwiz::training_flow::PhaseFollower follower;
    for (int k = 0; k < 20; ++k) follower.Observe(k % 2 == 1, k * 0.1);  // ten updates a second
    Check(!follower.Follows(), "parts that change faster than the eye: the steady cycle");
    follower.Reset();
    double clock = 0.0;
    for (int k = 0; k < 3; ++k) {
        follower.Observe(false, clock);        // collect 3 s
        follower.Observe(true, clock + 3.0);   // learn 1 s
        clock += 4.0;
    }
    Check(follower.Follows() && follower.Learning(), "slow parts are followed");
    Check(!MomentAt(RunKind::RL, 0.1, true, &follower).forward, "while the run learns, the gradients come back");
    follower.Observe(false, clock);
    Check(MomentAt(RunKind::RL, 3.7, true, &follower).forward,
          "while it collects, the data goes forward (the steady cycle would be learning at 3.7 s)");
    Check(MomentAt(RunKind::RL, 0.1, false, &follower).forward, "nothing learns: forward only");
    for (double t : {0.0, 0.33, 2.5, 7.77, 100.1}) {
        const float offset = MomentAt(RunKind::RL, t, true).offset;
        Check(offset >= 0.0f && offset < cyxwiz::training_flow::kLightGap, "the offset stays within one gap");
    }
}

void TestCollapsedSubgraph() {
    // Data Loader -> [subgraph: Dense -> ReLU] -> Dense -> loss, collapsed:
    // its wires end on the subgraph's node.
    std::vector<MLNode> nodes = {
        Node(3, NodeType::DataLoader, {P::Dataset}, {P::Tensor, P::Labels}),
        Node(20, NodeType::Subgraph, {P::Tensor}, {P::Tensor}),
        Node(7, NodeType::Dense, {P::Tensor}, {P::Tensor}),
        Node(8, NodeType::CrossEntropyLoss, {P::Tensor, P::Labels}, {P::Loss}),
    };
    std::vector<NodeLink> shown = {Wire(301, 3, 0, 20, 0), Wire(302, 20, 0, 7, 0), Wire(303, 7, 0, 8, 0),
                                   Wire(304, 3, 1, 8, 1)};
    gui::SubgraphData data;
    data.subgraph_node_id = 20;
    data.internal_nodes = {Node(21, NodeType::Dense, {P::Tensor}, {P::Tensor}),
                           Node(22, NodeType::ReLU, {P::Tensor}, {P::Tensor})};
    data.expanded = false;
    std::vector<gui::SubgraphData> subgraphs = {data};
    FlowGraph graph = Build(nodes, shown, nullptr, &subgraphs);
    Check(FlowOf(graph, 301).motion == Motion::Forward, "into the collapsed subgraph: data forward");
    Check(FlowOf(graph, 302).motion == Motion::ForwardAndBack, "out of it: a layer inside learns, so gradients come back");
    Check(Glows(graph, 20), "the collapsed subgraph's node glows for the layers inside");

    subgraphs[0].internal_nodes = {Node(21, NodeType::Normalize, {P::Tensor}, {P::Tensor})};
    graph = Build(nodes, shown, nullptr, &subgraphs);
    Check(FlowOf(graph, 302).motion == Motion::Forward && !Glows(graph, 20),
          "a subgraph with nothing that learns: data forward only");

    // Expanded: its steps are on the canvas and the wires end on them; the
    // subgraph's own node is not shown.
    subgraphs[0].expanded = true;
    std::vector<MLNode> expanded = {nodes[0], nodes[1], Node(21, NodeType::Dense, {P::Tensor}, {P::Tensor}), nodes[2],
                                    nodes[3]};
    std::vector<NodeLink> expanded_links = {Wire(301, 3, 0, 21, 0), Wire(302, 21, 0, 7, 0), Wire(303, 7, 0, 8, 0),
                                            Wire(304, 3, 1, 8, 1)};
    graph = Build(expanded, expanded_links, nullptr, &subgraphs);
    Check(FlowOf(graph, 302).motion == Motion::ForwardAndBack && Glows(graph, 21) && !Glows(graph, 20),
          "expanded: the step inside learns and glows itself");
}

void TestLearningNodes() {
    // An Embedding learns unless it keeps its loaded table; an extension
    // layer learns when the caller names it.
    std::vector<MLNode> nodes = {
        Node(3, NodeType::DataLoader, {P::Dataset}, {P::Tensor, P::Labels}),
        Node(4, NodeType::Embedding, {P::Tensor}, {P::Tensor}),
        Node(5, NodeType::PluginCustom, {P::Tensor}, {P::Tensor}),
        Node(8, NodeType::CrossEntropyLoss, {P::Tensor, P::Labels}, {P::Loss}),
    };
    std::vector<NodeLink> links = {Wire(401, 3, 0, 4, 0), Wire(402, 4, 0, 5, 0), Wire(403, 5, 0, 8, 0),
                                   Wire(404, 3, 1, 8, 1)};
    GraphInputs in;
    in.nodes = &nodes;
    in.shown_links = &links;
    FlowGraph graph = BuildFlowGraph(in);
    Check(FlowOf(graph, 401).motion == Motion::Forward && FlowOf(graph, 402).motion == Motion::ForwardAndBack &&
              Glows(graph, 4),
          "an Embedding learns");
    nodes[1].parameters["freeze"] = "true";
    graph = BuildFlowGraph(in);
    Check(!graph.any_gradients && graph.backward_nodes.empty(),
          "a frozen Embedding does not learn, nor an extension node the caller does not name");
    in.learning_extensions = {5};
    graph = BuildFlowGraph(in);
    Check(FlowOf(graph, 402).motion == Motion::Forward && FlowOf(graph, 403).motion == Motion::ForwardAndBack &&
              Glows(graph, 5) && !Glows(graph, 4),
          "a named extension layer learns");
}

void TestCanvasHover() {
    using namespace cyxwiz::studio_hover;
    MLNode node{};
    node.type = NodeType::MultiHeadAttention;
    for (const char* name : {"Query", "Key", "Value", "Mask"})
        node.inputs.push_back({100 + static_cast<int>(node.inputs.size()), PinType::Tensor, name, true});
    const auto query = Describe(node, node.inputs.front(), nullptr, 1);
    Check(query.usable && query.state == "Connected" && query.description.find("key") != std::string::npos,
          "self attention routes only Query");
    Check(Describe(node, node.inputs[1], nullptr, 0).state == "Unavailable" &&
          !Describe(node, node.inputs[2], nullptr, 0).usable &&
          Describe(node, node.inputs[3], nullptr, 1).contract == "Disconnect this pin",
          "reserved and unavailable inputs never own tensor evidence");
    Check(UniqueTensor(node, true), "sequential attention has one usable input");
    node.parameters = {{"causal", "false"}, {"position_encoding", "rope"}, {"qk_norm", "true"}};
    Check(AttentionSummary(node) == "RoPE · QK normalization", "only describe enabled attention settings");
    node.type = NodeType::CrossAttention;
    Check(Describe(node, node.inputs[1], nullptr, 1).usable && !UniqueTensor(node, true),
          "cross attention never borrows the query capture");
    node.type = NodeType::LSTM;
    node.outputs = {{9, PinType::Tensor, "Output", false}, {10, PinType::Tensor, "Hidden", false}};
    Check(UniqueTensor(node, false) && Describe(node, node.outputs[1], nullptr, 0).state == "Legacy",
          "legacy Hidden cannot receive a sequence capture");
    node.type = NodeType::PluginCustom;
    auto& p = node.inputs[0];
    p.name = "Samples";
    p.is_required = false;
    cyxwiz::NodeMetadata meta;
    meta.inputs = {{"Other", PinType::Tensor, true, "different pin"},
                   {"Samples", PinType::Tensor, false, "Example samples"}};
    auto port = Describe(node, p, &meta, 0);
    Check(port.description == "Example samples" && port.state == "Optional", "resolve dynamic ports by identity");
    p.description = "Instance help";
    p.is_variadic = true;
    p.min_connections = 2;
    p.max_connections = gui::PIN_UNLIMITED;
    port = Describe(node, p, &meta, 1);
    Check(port.description == p.description && port.state == "Incomplete" &&
          port.contract.find("unlimited") != std::string::npos, "instance contract with a variadic minimum");
    p.max_connections = 3;
    Check(Describe(node, p, nullptr, 4).state == "Over limit", "excess connections");
    meta.parameters = {{"secret", "password"}, {"file_name", "file"}, {"width", "int"}};
    node.parameters = {{"secret", "1234"}, {"file_name", "file"}, {"width", "16"}};
    Check(Setting(node, meta).second == "16", "do not put credentials or paths on hover");
    node.parameters["width"] = "malformed value";
    Check(Setting(node, meta).second.empty(), "omit unsupported parameter values");
}

}  // namespace

int main() {
    TestCanvasHover();
    TestModelPath();
    TestTags();
    TestFrozen();
    TestTwoLosses();
    TestStates();
    TestPpo();
    TestOffPolicy();
    TestCycle();
    TestCollapsedSubgraph();
    TestLearningNodes();
    std::cout << "training flow presentation: " << g_checks << " checks passed\n";
    return 0;
}
