#include "training_flow_presentation.h"

#include "compiled_node_presentation.h"
#include "data_input_presentation.h"
#include "execution_placement_plan.h"
#include "freeze_actions.h"
#include "frozen_layers.h"
#include "graph_compiler.h"
#include "loss_node_types.h"
#include "rl_graph_compile.h"
#include "run_measure.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz::training_flow {

namespace {

using gui::MLNode;
using gui::NodeLink;
using gui::NodeType;
using gui::PinType;
using IdSet = std::unordered_set<int>;

std::string Format(const char* format, double value) {
    char text[64];
    std::snprintf(text, sizeof(text), format, value);
    return text;
}

// A layer whose weights the run changes: one with weights that is not frozen
// (frozen_layers.h), an Embedding not set to keep its table, an RL head, or
// an extension layer the caller names.
bool Learns(const MLNode& node, const std::set<int>& learning_extensions) {
    switch (node.type) {
        case NodeType::PluginCustom:
            return learning_extensions.count(node.id) > 0;
        case NodeType::Embedding: {
            const auto freeze = node.parameters.find("freeze");
            return freeze == node.parameters.end() || freeze->second != "true";
        }
        case NodeType::PolicyHead:
        case NodeType::ValueHead:
        case NodeType::QHead:
            return true;
        default:
            return frozen::LayerNodeHoldsWeights(node.type) && !frozen::IsFrozen(node);
    }
}

// What a node shown on the canvas is in the run: a collapsed subgraph's node
// is all its steps are.
struct Role {
    bool learns = false;
    bool loss = false;
    bool optimizer = false;
    bool learner = false;
    NodeType type = NodeType::Dense;  // a shown node's own type (a collapsed subgraph: Subgraph)
};

// The nodes reached from `start` along `next`, `start` included.
IdSet Reach(const std::vector<int>& start, const std::unordered_map<int, std::vector<int>>& next) {
    IdSet seen(start.begin(), start.end());
    std::deque<int> queue(start.begin(), start.end());
    while (!queue.empty()) {
        const int id = queue.front();
        queue.pop_front();
        const auto it = next.find(id);
        if (it == next.end()) continue;
        for (int to : it->second)
            if (seen.insert(to).second) queue.push_back(to);
    }
    return seen;
}

bool In(const IdSet& set, int id) { return set.count(id) > 0; }

// A compiled shape in the canvas's words: "[64, 784]" -> "64 x 784"
std::string ShapeWords(const std::string& compiled) {
    std::string words;
    for (size_t i = 0; i < compiled.size(); ++i) {
        const char c = compiled[i];
        if (c == '[' || c == ']') continue;
        if (c == ',') {
            words += " x";
            continue;
        }
        words += c;
    }
    return words;
}

}  // namespace

std::vector<int> CompiledLossNodes(const TrainingConfiguration& config) {
    std::vector<int> ids;
    for (const auto& loss : RunLosses(config))
        if (loss.node_id >= 0) ids.push_back(loss.node_id);  // -1: a config with no loss node
    return ids;
}

FlowGraph BuildFlowGraph(const GraphInputs& in) {
    FlowGraph graph;
    if (!in.nodes || !in.shown_links) return graph;
    const auto& nodes = *in.nodes;
    const auto& links = *in.shown_links;

    if (!nodes.empty() && std::all_of(nodes.begin(), nodes.end(), [](const MLNode& n) {
            return gui::IsLanguageTrainingNode(n.type);
        })) {
        graph.kind = RunKind::Language;
        using Route = LinkFlow::Route;
        std::unordered_map<int, Route> routes;
        for (const auto& n : nodes) {
            Route route = Route::Input;
            switch (n.type) {
                case NodeType::LanguagePPO:
                case NodeType::LanguageGRPO:
                case NodeType::LanguageFitReward:
                    graph.readout_node = n.id;
                    graph.readout = n.type == NodeType::LanguageFitReward ? Readout::RankingLoss : Readout::Reward;
                    route = Route::Output;
                    break;
                case NodeType::LanguageRollouts: route = Route::Batch; break;
                case NodeType::LanguagePolicy: route = Route::Policy; break;
                case NodeType::LanguageAdam: route = Route::Optimizer; break;
                case NodeType::LanguagePairs: route = Route::Pairs; break;
                default: break;
            }
            routes.emplace(n.id, route);
            if (route == Route::Policy || route == Route::Batch || (graph.readout == Readout::Reward && route == Route::Output))
                graph.backward_nodes.push_back(n.id);
        }
        std::sort(graph.backward_nodes.begin(), graph.backward_nodes.end());
        for (const auto& link : links) {
            LinkFlow f{link.id, link.from_node, link.to_node};
            const auto from = routes.find(link.from_node);
            if (from != routes.end() && routes.count(link.to_node)) {
                f.route = from->second;
                const bool trainable = f.route == Route::Policy || f.route == Route::Batch;
                f.motion = trainable ? Motion::ForwardAndBack : Motion::Forward;
                graph.any_gradients |= trainable;
            }
            graph.links.push_back(std::move(f));
        }
        return graph;
    }

    // The node each graph node shows as: itself, or the collapsed subgraph it is in.
    std::unordered_map<int, int> shown_as;
    std::unordered_map<int, Role> roles;
    std::unordered_map<int, PinType> pin_types;
    const auto add_role = [&](int shown, const MLNode& node) {
        Role& role = roles[shown];
        role.learns = role.learns || Learns(node, in.learning_extensions);
        role.loss = role.loss || IsBuiltInLossNodeType(node.type);
        role.optimizer = role.optimizer || IsSupportedTrainingOptimizer(node.type);
        role.learner = role.learner || IsRLLearnerNode(node.type);
        shown_as[node.id] = shown;
    };
    IdSet expanded_wrappers;
    if (in.subgraphs) {
        for (const auto& data : *in.subgraphs) {
            if (data.expanded) {
                expanded_wrappers.insert(data.subgraph_node_id);
                continue;
            }
            for (const auto& inner : data.internal_nodes) add_role(data.subgraph_node_id, inner);
        }
    }
    std::unordered_map<int, const MLNode*> by_id;
    for (const auto& node : nodes) {
        if (In(expanded_wrappers, node.id)) continue;
        by_id[node.id] = &node;
        add_role(node.id, node);
        roles[node.id].type = node.type;
        for (const auto& pin : node.inputs) pin_types[pin.id] = pin.type;
        for (const auto& pin : node.outputs) pin_types[pin.id] = pin.type;
    }
    const auto shown = [&](int id) {
        const auto it = shown_as.find(id);
        return it == shown_as.end() ? -1 : it->second;
    };

    // The compile names the losses it trains and the optimizer; without one,
    // every loss and optimizer node on the canvas counts.
    std::vector<int> losses, optimizers, learners;
    if (in.config) {
        for (int id : CompiledLossNodes(*in.config))
            if (const int s = shown(id); s >= 0) losses.push_back(s);
        if (const int s = shown(in.config->optimizer_node_id); s >= 0) roles[s].optimizer = true;
    }
    for (const auto& [id, role] : roles) {
        if (!by_id.count(id)) continue;  // an expanded subgraph's step without its own entry
        if (role.loss && !in.config) losses.push_back(id);
        if (role.optimizer) optimizers.push_back(id);
        if (role.learner) learners.push_back(id);
    }
    if (losses.empty() && in.config)  // a compile that named no loss (it failed): the canvas's own
        for (const auto& [id, role] : roles)
            if (role.loss && by_id.count(id)) losses.push_back(id);
    for (auto* ids : {&losses, &optimizers, &learners}) {
        std::sort(ids->begin(), ids->end());
        ids->erase(std::unique(ids->begin(), ids->end()), ids->end());
    }

    graph.kind = !learners.empty() ? RunKind::RL : !losses.empty() ? RunKind::Model : RunKind::None;
    for (const auto& link : links) graph.links.push_back({link.id, link.from_node, link.to_node});
    if (graph.kind == RunKind::None) return graph;

    std::unordered_map<int, std::vector<int>> next, previous;
    for (const auto& link : links) {
        next[link.from_node].push_back(link.to_node);
        previous[link.to_node].push_back(link.from_node);
    }

    // The path: what feeds the losses (or the learner), and from a loss on
    // to the optimizer. Gradients come back only up to the losses.
    const IdSet sinks(graph.kind == RunKind::RL ? learners.begin() : losses.begin(),
                      graph.kind == RunKind::RL ? learners.end() : losses.end());
    const IdSet gradient_region = Reach(graph.kind == RunKind::RL ? learners : losses, previous);
    IdSet path = gradient_region;
    if (graph.kind == RunKind::Model) {
        const IdSet after_loss = Reach(losses, next);
        const IdSet to_optimizer = Reach(optimizers, previous);
        for (int id : after_loss)
            if (In(to_optimizer, id)) path.insert(id);
    }

    // The nodes at or after a learning layer, along the path.
    std::vector<int> learning;
    for (int id : path) {
        const auto role = roles.find(id);
        if (role != roles.end() && role->second.learns && !In(sinks, id)) learning.push_back(id);
    }
    std::unordered_map<int, std::vector<int>> next_on_path;
    for (const auto& link : links)
        if (In(path, link.from_node) && In(path, link.to_node)) next_on_path[link.from_node].push_back(link.to_node);
    const IdSet after_learning = Reach(learning, next_on_path);
    for (int id : after_learning)
        if (In(gradient_region, id)) graph.backward_nodes.push_back(id);
    std::sort(graph.backward_nodes.begin(), graph.backward_nodes.end());

    const auto pin_is = [&](int pin, PinType type) {
        const auto it = pin_types.find(pin);
        return it != pin_types.end() && it->second == type;
    };

    // RL: the learner and its run's configuration.
    const RLTrainingConfiguration* rl = in.rl ? in.rl : (in.config && in.config->rl ? in.config->rl.get() : nullptr);
    if (graph.kind == RunKind::RL) {
        const auto learner = by_id.find(learners.front());
        const NodeType type = learner != by_id.end() ? learner->second->type : NodeType::PPO;
        const RLAlgorithm algorithm = rl ? rl->algorithm : RLAlgorithmOf(type);
        graph.learner = RLAlgorithmName(algorithm);
        graph.off_policy = IsOffPolicy(algorithm);
        if (learners.size() == 1) {
            graph.readout_node = learners.front();
            graph.readout = Readout::MeanReturn;
        }
    } else if (losses.size() == 1) {
        // Under the one loss: the figure the run scores it with, as the
        // Dashboard does. Without a compile, by its type: concordance for a
        // time-to-event loss (known only after a whole pass), the regression
        // figure for a regression loss, accuracy for the other built-in
        // losses, nothing for an extension loss or one that compares pairs.
        graph.readout_node = losses.front();
        const auto compiled = in.config ? RunLosses(*in.config) : std::vector<CompiledLoss>{};
        if (compiled.size() == 1 && shown(compiled.front().node_id) == losses.front()) {
            graph.readout = !compiled.front().extension_type_id.empty() || LossComparesPairs(compiled.front().type)
                                ? Readout::None
                            : IsTimeToEventLossType(compiled.front().type) ? Readout::Concordance
                            : compiled.front().continuous                  ? Readout::MeanAbsoluteError
                                                                           : Readout::Accuracy;
        } else {
            const NodeType type = roles[losses.front()].type;
            graph.readout = LossComparesPairs(type)          ? Readout::None
                            : IsTimeToEventLossType(type)    ? Readout::Concordance
                            : IsRegressionTrainingLoss(type) ? Readout::MeanAbsoluteError
                            : IsBuiltInLossNodeType(type)  ? Readout::Accuracy
                                                           : Readout::None;
        }
        if (graph.readout == Readout::None) graph.readout_node = -1;
    }

    // The batch shape the compile gives a layer at its output or input, in
    // the Properties card's words.
    IdSet layers;
    if (in.config)
        for (const auto& layer : in.config->layers) layers.insert(layer.node_id);
    std::map<int, CompiledNodeCard> cards;
    const auto card = [&](int id) -> const CompiledNodeCard& {
        auto it = cards.find(id);
        if (it != cards.end()) return it->second;
        CompiledNodeInputs inputs;
        inputs.state = LiveCompileState::Compiled;
        inputs.config = in.config;
        return cards.emplace(id, BuildCompiledNodeCard(nodes, links, id, inputs)).first->second;
    };
    const auto known = [](const std::string& shape) { return !shape.empty() && shape != "-"; };
    std::unordered_map<int, int> links_in;
    for (const auto& link : links) ++links_in[link.to_node];

    // Before the model's first layers (a Data Loader, a Normalize): the
    // batch the compile feeds the model, where every first layer takes it as
    // it is. A step that changes the shape on the way makes it unknown.
    IdSet after_layers;
    std::string model_input_batch;
    if (in.config && in.config->batch_size > 0 && !in.config->input_shape.empty()) {
        std::vector<int> on_path;
        for (int id : layers)
            if (const int s = shown(id); s >= 0 && In(path, s)) on_path.push_back(s);
        after_layers = Reach(on_path, next_on_path);
        std::unordered_map<int, std::vector<int>> previous_on_path;
        for (const auto& [from, tos] : next_on_path)
            for (int to : tos) previous_on_path[to].push_back(from);
        bool any = false, keeps = true;
        for (const auto& layer : in.config->layers) {
            const int s = shown(layer.node_id);
            if (s < 0 || !In(path, s)) continue;
            const auto before = previous_on_path.find(s);
            const bool first = before != previous_on_path.end() &&
                               std::any_of(before->second.begin(), before->second.end(),
                                           [&](int id) { return !In(after_layers, id); });
            if (!first) continue;
            any = true;
            keeps = keeps && layer.input_shape == in.config->input_shape;
        }
        if (any && keeps) {
            std::vector<size_t> batch_shape{static_cast<size_t>(in.config->batch_size)};
            batch_shape.insert(batch_shape.end(), in.config->input_shape.begin(), in.config->input_shape.end());
            model_input_batch = ShapeWords(FormatCompiledShape(batch_shape));
        }
    }

    int environment = rl ? shown(rl->environment_node_id) : -1;
    if (environment < 0)
        for (const auto& node : nodes)
            if (node.type == NodeType::RLEnvironment && by_id.count(node.id)) environment = node.id;
    for (size_t i = 0; i < links.size(); ++i) {
        const NodeLink& link = links[i];
        LinkFlow& flow = graph.links[i];
        if (!In(path, link.from_node) || !In(path, link.to_node)) continue;
        flow.labels = pin_is(link.from_pin, PinType::Labels) || pin_is(link.to_pin, PinType::Labels);
        flow.motion = !flow.labels && In(after_learning, link.from_node) && In(gradient_region, link.to_node) &&
                              !In(sinks, link.from_node)
                          ? Motion::ForwardAndBack
                          : Motion::Forward;
        graph.any_gradients = graph.any_gradients || flow.motion == Motion::ForwardAndBack;

        if (graph.kind == RunKind::Model) {
            flow.loss = losses.size() == 1 && link.from_node == losses.front();
            // The data's way in: the Data Input's rows, and the part of the
            // Data Split the Loader reads
            const auto from = by_id.find(link.from_node);
            const auto to = by_id.find(link.to_node);
            if (from != by_id.end() && pin_is(link.from_pin, PinType::Dataset)) {
                if (from->second->type == NodeType::DataInput) {
                    const auto rows = in.input_rows.find(link.from_node);
                    if (rows != in.input_rows.end() && rows->second > 0)
                        flow.tag = data_input_view::FormatCount(rows->second) + " rows";
                } else if (from->second->type == NodeType::DataSplit && to != by_id.end() &&
                           to->second->type == NodeType::DataLoader) {
                    flow.split_part = true;
                }
                continue;
            }
            if (!in.config) continue;
            if (flow.labels) {
                if (in.config->batch_size > 0) flow.tag = std::to_string(in.config->batch_size) + " labels";
                continue;
            }
            if (In(layers, link.from_node) && from != by_id.end() && from->second->outputs.size() == 1 &&
                known(card(link.from_node).output_batch)) {
                flow.tag = ShapeWords(card(link.from_node).output_batch);
            } else if (In(layers, link.to_node) && links_in[link.to_node] == 1 && known(card(link.to_node).input_batch)) {
                flow.tag = ShapeWords(card(link.to_node).input_batch);
            } else if (!model_input_batch.empty() && !In(after_layers, link.from_node) &&
                       pin_is(link.from_pin, PinType::Tensor)) {
                flow.tag = model_input_batch;
            }
            continue;
        }

        // RL: what the Environment sends, and what the heads give the learner.
        const bool to_learner = In(sinks, link.to_node);
        if (link.from_node == environment) {
            flow.rewards = to_learner || pin_is(link.from_pin, PinType::Environment);
            flow.observations = !flow.rewards;
        }
        if (!rl) continue;
        if (flow.rewards) {
            flow.tag = "rewards, episode ends";
        } else if (flow.observations) {
            if (rl->observation_size > 0)
                flow.tag = std::to_string(rl->copies) + " x " + std::to_string(rl->observation_size);
        } else if (to_learner && link.from_node == shown(rl->policy_head_node_id)) {
            flow.tag = std::to_string(rl->policy_outputs) + " actions";
        } else if (to_learner && link.from_node == shown(rl->value_head_node_id)) {
            flow.tag = "state value";
        } else if (to_learner && link.from_node == shown(rl->q_head_node_id)) {
            flow.tag = rl->algorithm == RLAlgorithm::DQN ? std::to_string(rl->policy_outputs) + " action values"
                                                         : std::string("action value");
        }
    }
    return graph;
}

Frame Present(const FlowGraph& graph, const RunSnapshot& run) {
    Frame frame;
    frame.active = run.kind != RunKind::None && run.kind == graph.kind;
    if (!frame.active) return frame;
    frame.moving = run.state == RunState::Running;
    // Nothing false: no gradients while nothing learns (a frozen model, an
    // off-policy run before its first gradient step, a validation pass).
    frame.gradients = graph.any_gradients && run.pass == Pass::Train &&
                      (graph.kind == RunKind::Model || !graph.off_policy || run.learned);
    if (graph.kind == RunKind::Language) {
        frame.phase = run.phase;
        frame.moving &= run.phase != language_graph::Phase::Preparing;
        frame.gradients &= run.phase == language_graph::Phase::UpdatePolicy;
    }
    frame.part_tag = run.pass == Pass::Validation ? "Validation part"
                     : run.pass == Pass::Test     ? "Test part"
                                                  : "Train part";
    if (run.loss && std::isfinite(*run.loss)) frame.loss_tag = Format("loss %.4f", *run.loss);
    switch (graph.readout) {
        case Readout::Accuracy:
            if (run.accuracy && std::isfinite(*run.accuracy) && IsAccuracy(*run.accuracy))
                frame.readout = Format("accuracy %.2f%%", static_cast<double>(*run.accuracy) * 100.0);
            break;
        case Readout::Concordance:
            if (!frame.loss_tag.empty()) frame.readout = "C-index after pass";
            break;
        case Readout::MeanAbsoluteError:
            if (run.mean_absolute_error && std::isfinite(*run.mean_absolute_error))
                frame.readout = Format("mean absolute error %.4g", *run.mean_absolute_error);
            break;
        case Readout::MeanReturn:
            if (run.mean_return && std::isfinite(*run.mean_return))
                frame.readout = Format("mean return %.1f", *run.mean_return);
            break;
        case Readout::Reward:
            if (run.reward && std::isfinite(*run.reward)) frame.readout = Format("reward %.4g", *run.reward);
            break;
        case Readout::RankingLoss:
            frame.readout = frame.loss_tag;
            break;
        case Readout::None:
            break;
    }
    return frame;
}

Motion EffectiveMotion(const LinkFlow& link, const Frame& frame) {
    if (!frame.active) return Motion::Still;
    using Route = LinkFlow::Route;
    using Phase = language_graph::Phase;
    if (link.route != Route::Other) {
        const auto phase = frame.phase;
        switch (link.route) {
            case Route::Output: return phase == Phase::Publish ? Motion::Forward : Motion::Still;
            case Route::Policy:
            case Route::Batch:
                if (frame.gradients) return Motion::ForwardAndBack;
                return (phase == Phase::Collect || phase == Phase::Verify) ? Motion::Forward : Motion::Still;
            case Route::Optimizer: return phase == Phase::UpdatePolicy ? Motion::Forward : Motion::Still;
            case Route::Pairs: return phase == Phase::Fit || phase == Phase::Verify ? Motion::Forward : Motion::Still;
            case Route::Input:
                return phase == Phase::Collect || phase == Phase::Fit || phase == Phase::Verify
                           ? Motion::Forward : Motion::Still;
            default: break;
        }
    }
    if (link.motion == Motion::ForwardAndBack && !frame.gradients) return Motion::Forward;
    return link.motion;
}

const std::string& TagText(const LinkFlow& link, const Frame& frame) {
    return link.loss ? frame.loss_tag : link.split_part ? frame.part_tag : link.tag;
}

std::string HoverLine(const FlowGraph& graph, const LinkFlow& link, const Frame& frame) {
    if (!frame.active) return {};
    const Motion motion = EffectiveMotion(link, frame);
    if (graph.kind == RunKind::Language) {
        if (motion == Motion::Still) return "Waiting for the next stage";
        if (motion == Motion::ForwardAndBack) return "Updating the policy from the verified batch";
        return "Language training data moving forward";
    }
    if (motion == Motion::Still) return "Nothing moves here: this wire is not on the training path";
    if (link.labels) return "Labels going forward to the loss";
    if (link.loss) return "The loss going to the optimizer";
    if (link.rewards) return "Rewards and episode ends going to " + graph.learner;
    const char* what = link.observations ? "Observations going forward" : "Data going forward";
    return std::string(what) + (motion == Motion::ForwardAndBack ? ", then its gradients coming back" : "");
}

Moment MomentAt(RunKind kind, double seconds, bool gradients, const PhaseFollower* follower) {
    Moment moment;
    const double period = kind == RunKind::RL ? kRLCycleSeconds : kModelCycleSeconds;
    const double share = kind == RunKind::RL ? kRLForwardShare : kModelForwardShare;
    const double t = std::max(0.0, seconds);
    moment.cycle = static_cast<int64_t>(std::floor(t / period));
    if (gradients) moment.forward = follower && follower->Follows() ? !follower->Learning()
                                                                    : std::fmod(t, period) / period < share;
    if (kind == RunKind::Language) moment.forward = !gradients;
    const double travelled = std::fmod(t * kLightSpeed, static_cast<double>(kLightGap));
    moment.offset = static_cast<float>(moment.forward ? travelled : kLightGap - travelled);
    if (moment.offset >= kLightGap) moment.offset -= kLightGap;
    return moment;
}

void PhaseFollower::Observe(bool learning, double seconds) {
    if (seen_ && learning == learning_) return;
    if (!learning) {  // a collect starts: one cycle since the last
        if (collect_seen_) {
            const double cycle = seconds - collect_started_;
            cycle_seconds_ = cycles_ == 0 ? cycle : 0.5 * cycle_seconds_ + 0.5 * cycle;
            ++cycles_;
        }
        collect_seen_ = true;
        collect_started_ = seconds;
    }
    seen_ = true;
    learning_ = learning;
}

}  // namespace cyxwiz::training_flow
