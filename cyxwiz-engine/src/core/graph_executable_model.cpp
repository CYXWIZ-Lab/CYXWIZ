#include "graph_executable_model.h"
#include "dataset_batcher.h"
#include "training_profile_fence.h"

#include <cyxwiz/debug_hooks.h>
#include <cyxwiz/device_memory.h>

#include <chrono>
#include <sstream>

#include <algorithm>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz {

namespace {

// The labels a data step hands to a loss's Targets pin (every loss's).
bool FeedsLossTargets(const CompiledGraphPlan& plan, const CompiledGraphEdge& edge) {
    return std::any_of(plan.heads.begin(), plan.heads.end(), [&edge](const CompiledLossHead& head) {
        return edge.to_node_id == head.loss_node_id && edge.to_pin_id == head.label_target_pin_id;
    });
}

bool IsLabelEdge(const CompiledGraphPlan& plan, const CompiledGraphEdge& edge) {
    return edge.from_node_id == plan.data_node_id && edge.from_pin_id == plan.label_pin_id &&
           FeedsLossTargets(plan, edge);
}

// "text, speaker": the parts the model reads as inputs.
std::string FieldPinNames(const CompiledGraphPlan& plan) {
    std::string names;
    for (const CompiledFieldPin& pin : plan.field_pins)
        if (pin.role == FieldRole::Input) names += (names.empty() ? "" : ", ") + pin.name;
    return names;
}

bool IsLossToOptimizerEdge(const CompiledGraphPlan& plan,
                           const CompiledGraphEdge& edge) {
    return plan.optimizer_node_id >= 0 && edge.to_node_id == plan.optimizer_node_id &&
           std::any_of(plan.heads.begin(), plan.heads.end(), [&edge](const CompiledLossHead& head) {
               return edge.from_node_id == head.loss_node_id && edge.from_pin_id == head.loss_output_pin_id;
           });
}

void SetReason(std::string* reason, const std::string& value) {
    if (reason) {
        *reason = value;
    }
}

void SortByInputPin(std::vector<CompiledGraphEdge>& edges, const CompiledGraphNode& node) {
    if (edges.size() < 2) return;
    const auto pin_index = [&node](int pin_id) {
        const auto found = std::find(node.input_pin_ids.begin(), node.input_pin_ids.end(), pin_id);
        return found == node.input_pin_ids.end() ? node.input_pin_ids.size()
                                                 : static_cast<size_t>(found - node.input_pin_ids.begin());
    };
    std::stable_sort(edges.begin(), edges.end(), [&](const CompiledGraphEdge& a, const CompiledGraphEdge& b) {
        return pin_index(a.to_pin_id) < pin_index(b.to_pin_id);
    });
}

// Cross Attention requires the first edge for each declared pin. A
// disconnected layer must still fail when it is executed, even after sorting.
// A pin the metadata marks not required (TOFIX251 251.16) and nothing feeds
// keeps its place with an edge from no node (UnwiredOptionalInput): the
// layer gets an empty tensor there and gives it no gradient.
std::vector<CompiledGraphEdge> TensorIncomingEdgesByPin(
    const std::vector<CompiledGraphEdge>& incoming, const CompiledGraphNode& node) {
    std::vector<CompiledGraphEdge> edges;
    edges.reserve(node.input_pin_ids.size());
    for (int pin_id : node.input_pin_ids) {
        const auto found = std::find_if(incoming.begin(), incoming.end(),
                                        [pin_id](const CompiledGraphEdge& edge) { return edge.to_pin_id == pin_id; });
        if (found == incoming.end()) {
            const auto& optional = node.optional_input_pin_ids;
            if (std::find(optional.begin(), optional.end(), pin_id) == optional.end()) return {};
            edges.push_back({-1, -1, node.node_id, pin_id});
            continue;
        }
        edges.push_back(*found);
    }
    return edges;
}

bool UnwiredOptionalInput(const CompiledGraphEdge& edge) { return edge.from_node_id < 0; }

// A gradient a layer gives no input (an empty Tensor: Durations, Predicted).
bool NoGradient(const Tensor& grad) { return grad.Shape().empty() || grad.NumElements() == 0; }

void RequireLayerInputs(const std::vector<CompiledGraphEdge>& incoming, int node_id) {
    if (incoming.empty()) {
        throw std::runtime_error("GraphExecutableModel layer node " + std::to_string(node_id) +
                                 " has an unconnected input");
    }
}

// The edge into a head's Predictions pin.
const CompiledGraphEdge* PredictionEdge(const CompiledGraphPlan& plan, const CompiledLossHead& head) {
    for (const auto& edge : plan.edges) {
        if (edge.to_node_id == head.loss_node_id &&
            edge.to_pin_id == head.prediction_pin_id) {
            return &edge;
        }
    }
    return nullptr;
}

// Add / Multiply / Average: one rank, and where two inputs differ one of them
// is 1 (MergeBroadcastShape, the compiler's rule). Equal shapes pass as before.
void RequireMergeShapes(const std::vector<const Tensor*>& inputs) {
    std::vector<size_t> merged = inputs.front()->Shape();
    for (size_t i = 1; i < inputs.size(); ++i) {
        const auto next = MergeBroadcastShape(merged, inputs[i]->Shape());
        if (!next) {
            throw std::runtime_error("GraphExecutableModel merge forward: inputs " + TensorShapeText(merged) +
                                     " and " + TensorShapeText(inputs[i]->Shape()) +
                                     " neither match nor broadcast (one rank; where they differ, one is 1)");
        }
        merged = *next;
    }
}

// The gradient of an input the merge broadcast: summed over each axis where
// the input is 1 and the output is not, as autograd does. An input of the
// output's shape takes the gradient as it is.
Tensor SumOverBroadcastAxes(Tensor grad, const std::vector<size_t>& shape) {
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (shape[axis] == 1 && grad.Shape()[axis] != 1) grad = grad.Sum(static_cast<int>(axis), true);
    }
    return grad;
}

int ParseIntParam(const std::map<std::string, std::string>& params,
                  const std::string& key,
                  int fallback) {
    auto it = params.find(key);
    if (it == params.end() || it->second.empty()) {
        return fallback;
    }
    try {
        size_t parsed = 0;
        const int value = std::stoi(it->second, &parsed);
        if (parsed != it->second.size()) {
            throw std::runtime_error("GraphExecutableModel integer parameter has trailing text");
        }
        return value;
    } catch (...) {
        throw std::runtime_error("GraphExecutableModel invalid integer parameter '" + key + "'");
    }
}

int GraphOpConcatDim(const CompiledGraphNode& node) {
    return ParseIntParam(node.parameters, "dim", 1);
}

std::string GraphOpParam(const CompiledGraphNode& node,
                         const std::string& key,
                         const std::string& fallback) {
    auto it = node.parameters.find(key);
    return it != node.parameters.end() && !it->second.empty()
        ? it->second
        : fallback;
}

Tensor RunMergeForward(gui::NodeType type, const std::vector<const Tensor*>& inputs) {
    if (inputs.size() < 2) {
        throw std::runtime_error("GraphExecutableModel merge op needs at least two inputs");
    }
    RequireMergeShapes(inputs);

    if (type == gui::NodeType::Add || type == gui::NodeType::Average) {
        Tensor output = inputs.front()->Clone();
        for (size_t i = 1; i < inputs.size(); ++i) {
            output = output + *inputs[i];
        }
        if (type == gui::NodeType::Average) {
            output = output * (1.0f / static_cast<float>(inputs.size()));
        }
        return output;
    }
    if (type == gui::NodeType::Multiply) {
        Tensor output = inputs.front()->Clone();
        for (size_t i = 1; i < inputs.size(); ++i) {
            output = output * *inputs[i];
        }
        return output;
    }

    throw std::runtime_error("GraphExecutableModel unsupported graph op");
}

Tensor RunMaskForward(const CompiledGraphNode& node,
                      const std::vector<const Tensor*>& inputs) {
    if (node.type == gui::NodeType::TensorCompare) {
        if (inputs.size() != 2) {
            throw std::runtime_error("GraphExecutableModel TensorCompare needs exactly two inputs");
        }
        const std::string op = GraphOpParam(node, "op", ">");
        if (op == ">") return *inputs[0] > *inputs[1];
        if (op == ">=") return *inputs[0] >= *inputs[1];
        if (op == "<") return *inputs[0] < *inputs[1];
        if (op == "<=") return *inputs[0] <= *inputs[1];
        if (op == "==") return *inputs[0] == *inputs[1];
        if (op == "!=") return *inputs[0] != *inputs[1];
        throw std::runtime_error("GraphExecutableModel TensorCompare unsupported op");
    }

    if (node.type == gui::NodeType::TensorLogicalMask) {
        if (inputs.size() != 2) {
            throw std::runtime_error("GraphExecutableModel TensorLogicalMask needs exactly two inputs");
        }
        const std::string op = GraphOpParam(node, "op", "and");
        if (op == "and") return *inputs[0] && *inputs[1];
        if (op == "or") return *inputs[0] || *inputs[1];
        throw std::runtime_error("GraphExecutableModel TensorLogicalMask supports only op=and/or for two inputs");
    }

    throw std::runtime_error("GraphExecutableModel unsupported mask graph op");
}

Tensor RunLinalgForward(const CompiledGraphNode& node,
                        const std::vector<const Tensor*>& inputs) {
    if (node.type == gui::NodeType::TensorDot) {
        if (inputs.size() != 2) {
            throw std::runtime_error("GraphExecutableModel TensorDot needs exactly two inputs");
        }
        if (inputs[0]->GetDataType() != inputs[1]->GetDataType()) {
            throw std::runtime_error("GraphExecutableModel TensorDot input data types must match");
        }
        return inputs[0]->Dot(*inputs[1]);
    }
    if (node.type == gui::NodeType::TensorBatchMatMul) {
        // [N, n, k] x [N, k, m] -> [N, n, m] (torch.bmm), A = Input 1 (pin order).
        if (inputs.size() != 2) {
            throw std::runtime_error("GraphExecutableModel TensorBatchMatMul needs exactly two inputs");
        }
        return inputs[0]->BatchMatMul(*inputs[1]);
    }

    throw std::runtime_error("GraphExecutableModel unsupported linalg graph op");
}

Tensor RunConcatForward(const CompiledGraphNode& node,
                        const std::vector<const Tensor*>& inputs) {
    if (inputs.size() < 2) {
        throw std::runtime_error("GraphExecutableModel Concatenate needs at least two inputs");
    }

    std::vector<Tensor> values;
    values.reserve(inputs.size());
    for (const Tensor* input : inputs) {
        values.push_back(input->Clone());
    }
    return Tensor::Cat(values, GraphOpConcatDim(node));
}

std::vector<Tensor> RunMergeBackward(gui::NodeType type,
                                     const std::vector<const Tensor*>& inputs,
                                     const Tensor& grad_output) {
    std::vector<Tensor> grads;
    grads.reserve(inputs.size());

    if (type == gui::NodeType::Add) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            grads.push_back(SumOverBroadcastAxes(grad_output.Clone(), inputs[i]->Shape()));
        }
        return grads;
    }
    if (type == gui::NodeType::Average) {
        const float scale = 1.0f / static_cast<float>(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            grads.push_back(SumOverBroadcastAxes(grad_output * scale, inputs[i]->Shape()));
        }
        return grads;
    }
    if (type == gui::NodeType::Multiply) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            Tensor grad = grad_output.Clone();
            for (size_t j = 0; j < inputs.size(); ++j) {
                if (i != j) {
                    grad = grad * *inputs[j];
                }
            }
            grads.push_back(SumOverBroadcastAxes(std::move(grad), inputs[i]->Shape()));
        }
        return grads;
    }

    throw std::runtime_error("GraphExecutableModel unsupported graph op backward");
}

std::vector<Tensor> RunMaskBackward(const std::vector<const Tensor*>& inputs,
                                    const Tensor& grad_output) {
    std::vector<Tensor> grads;
    grads.reserve(inputs.size());
    for (const Tensor* input : inputs) {
        grads.push_back(Tensor::Zeros(input->Shape(), grad_output.GetDataType()));
    }
    return grads;
}

std::vector<Tensor> RunLinalgBackward(const CompiledGraphNode& node,
                                      const std::vector<const Tensor*>& inputs,
                                      const Tensor& grad_output) {
    if (node.type == gui::NodeType::TensorBatchMatMul) {
        if (inputs.size() != 2) {
            throw std::runtime_error("GraphExecutableModel TensorBatchMatMul backward needs exactly two inputs");
        }
        // dA = G B^T, dB = A^T G (per batch).
        return {grad_output.BatchMatMul(inputs[1]->Transpose(1, 2)),
                inputs[0]->Transpose(1, 2).BatchMatMul(grad_output)};
    }
    if (node.type == gui::NodeType::TensorDot) {
        if (inputs.size() != 2) {
            throw std::runtime_error("GraphExecutableModel TensorDot backward needs exactly two inputs");
        }
        if (inputs[0]->Shape() != inputs[1]->Shape()) {
            throw std::runtime_error("GraphExecutableModel TensorDot backward input shapes must match");
        }
        if (inputs[0]->Shape().size() == 2) {
            const auto& shape = inputs[0]->Shape();
            const size_t batch = shape[0];
            if (grad_output.NumElements() != batch) {
                throw std::runtime_error("GraphExecutableModel TensorDot backward 2D requires one gradient per batch row");
            }
            const DataType dtype = inputs[0]->GetDataType();
            if (dtype != DataType::Float32 && dtype != DataType::Float64) {
                throw std::runtime_error("GraphExecutableModel TensorDot 2D backward supports only floating tensors");
            }
            // Each row's gradient scales that row of the other input (device broadcast).
            const Tensor scale = grad_output.Reshape({batch, 1});
            return {*inputs[1] * scale, *inputs[0] * scale};
        }
        if (grad_output.NumElements() != 1) {
            throw std::runtime_error("GraphExecutableModel TensorDot backward requires scalar gradient");
        }
        const Tensor scale = grad_output.Reshape({1});
        return {*inputs[1] * scale, *inputs[0] * scale};
    }

    throw std::runtime_error("GraphExecutableModel unsupported linalg graph op backward");
}

std::vector<Tensor> RunConcatBackward(const CompiledGraphNode& node,
                                      const std::vector<const Tensor*>& inputs,
                                      const Tensor& grad_output) {
    std::vector<int> sizes;
    sizes.reserve(inputs.size());
    const int dim = GraphOpConcatDim(node);
    for (const Tensor* input : inputs) {
        const auto& shape = input->Shape();
        const int rank = static_cast<int>(shape.size());
        const int axis = dim < 0 ? dim + rank : dim;
        if (axis < 0 || axis >= rank) {
            throw std::runtime_error("GraphExecutableModel Concatenate dim is out of range");
        }
        const size_t size = shape[static_cast<size_t>(axis)];
        if (size > static_cast<size_t>((std::numeric_limits<int>::max)())) {
            throw std::runtime_error("GraphExecutableModel Concatenate split size is too large");
        }
        sizes.push_back(static_cast<int>(size));
    }
    return grad_output.Split(sizes, dim);
}

// Split (TOFIX140 A2): Output 1 takes the first split_size entries along dim
// and Output 2 the rest, torch.split(x, [s, n - s], dim). Tensors here are
// [N, ...] rows, so dim 0 (the batch) cannot be split.
int SplitAxis(const CompiledGraphNode& node, const Tensor& input) {
    const int dim = ParseIntParam(node.parameters, "dim", 1);
    return dim < 0 ? dim + static_cast<int>(input.Shape().size()) : dim;
}

std::vector<int> SplitSizes(const CompiledGraphNode& node, const Tensor& input) {
    const auto& shape = input.Shape();
    const int axis = SplitAxis(node, input);
    if (axis <= 0 || axis >= static_cast<int>(shape.size())) {
        throw std::runtime_error(
            "GraphExecutableModel Split dim must be a sample dimension, not the batch");
    }
    const size_t size = shape[static_cast<size_t>(axis)];
    const int first = ParseIntParam(node.parameters, "split_size", 1);
    if (first <= 0 || static_cast<size_t>(first) >= size ||
        size > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        throw std::runtime_error(
            "GraphExecutableModel Split split_size must leave both outputs non-empty");
    }
    return {first, static_cast<int>(size) - first};
}

// The data's rows [N, C*L], channel after channel, as steps [N, L, C].
Tensor RowsAsSteps(const Tensor& rows, const std::vector<size_t>& sample) {
    const size_t steps = sample[0], channels = sample[1];
    const size_t batch = rows.Shape().empty() ? 0 : rows.Shape().front();
    if (rows.NumElements() != batch * channels * steps) {
        throw std::runtime_error("GraphExecutableModel: a layer reads the data's rows as [" + std::to_string(steps) +
                                 " steps, " + std::to_string(channels) + " features], and the batch is " +
                                 TensorShapeText(rows.Shape()));
    }
    if (channels == 1) return rows.Reshape({batch, steps, 1});
    return rows.Reshape({batch, channels, steps}).Permute({0, 2, 1});
}

// The gradient of those steps, back in the rows' shape.
Tensor StepsAsRows(const Tensor& gradient, const std::vector<size_t>& rows_shape) {
    if (gradient.Shape().size() != 3) {
        throw std::runtime_error("GraphExecutableModel: a layer on the data's steps gave the gradient " +
                                 TensorShapeText(gradient.Shape()) + ", not [N, L, C]");
    }
    return gradient.Shape().back() == 1 ? gradient.Reshape(rows_shape)
                                        : gradient.Permute({0, 2, 1}).Reshape(rows_shape);
}

// Gradients are kept per output pin: a node with two outputs (Split) gets
// one gradient per branch, and their shapes differ.
using PinKey = std::pair<int, int>;

void AccumulatePinGrad(std::map<PinKey, Tensor>& grads, int node_id, int pin_id,
                       const Tensor& grad) {
    auto it = grads.find({node_id, pin_id});
    if (it == grads.end()) {
        grads.emplace(PinKey{node_id, pin_id}, grad.Clone());
    } else {
        it->second = it->second + grad;
    }
}

} // namespace

std::vector<GraphExecutableModel::NodeEdges> GraphExecutableModel::BuildNodeEdges(
    const CompiledGraphPlan& plan) {
    std::vector<NodeEdges> result(plan.nodes.size());
    std::unordered_map<int, size_t> positions;
    positions.reserve(plan.nodes.size());
    for (size_t i = 0; i < plan.nodes.size(); ++i) {
        const int id = plan.nodes[i].node_id;
        if (!positions.emplace(id, i).second) {
            throw std::invalid_argument("GraphExecutableModel duplicate node id " + std::to_string(id));
        }
    }
    for (const auto& edge : plan.edges) {
        if (IsLabelEdge(plan, edge) || IsLossToOptimizerEdge(plan, edge)) continue;
        const auto to = positions.find(edge.to_node_id);
        if (to != positions.end()) result[to->second].incoming.push_back(edge);
        const auto from = positions.find(edge.from_node_id);
        if (from != positions.end() && result[from->second].output_pin < 0) {
            result[from->second].output_pin = edge.from_pin_id;
        }
    }
    for (size_t i = 0; i < plan.nodes.size(); ++i) {
        SortByInputPin(result[i].incoming, plan.nodes[i]);
    }
    return result;
}

GraphExecutableModel::GraphExecutableModel(std::unique_ptr<SequentialModel> model,
                                           CompiledGraphPlan plan,
                                           std::vector<int> layer_node_ids)
    : GraphExecutableModel(std::move(model),
                           std::move(plan),
                           std::move(layer_node_ids),
                           {}) {
}

GraphExecutableModel::GraphExecutableModel(std::unique_ptr<SequentialModel> model,
                                           CompiledGraphPlan plan,
                                           std::vector<int> layer_node_ids,
                                           std::vector<int> graph_op_node_ids)
    : model_(std::move(model)),
      plan_(std::move(plan)),
      layer_node_ids_(std::move(layer_node_ids)),
      graph_op_node_ids_(std::move(graph_op_node_ids)) {
    if (!model_) {
        throw std::invalid_argument("GraphExecutableModel requires a model");
    }
    if (model_->Size() != layer_node_ids_.size()) {
        throw std::invalid_argument(
            "GraphExecutableModel module count does not match layer node ids");
    }
    if (!plan_.available || plan_.data_node_id < 0 || plan_.heads.empty() ||
        std::any_of(plan_.heads.begin(), plan_.heads.end(),
                    [](const CompiledLossHead& head) { return head.loss_node_id < 0; })) {
        throw std::invalid_argument(
            "GraphExecutableModel requires an available data-to-loss graph plan");
    }
    const std::vector<size_t>* rows_as_steps = nullptr;
    for (const CompiledGraphEdge& edge : plan_.edges) {
        if (edge.rows_as_steps.empty()) continue;
        if (edge.rows_as_steps.size() != 2 || edge.rows_as_steps[0] == 0 || edge.rows_as_steps[1] == 0 ||
            (rows_as_steps && *rows_as_steps != edge.rows_as_steps)) {
            throw std::invalid_argument("GraphExecutableModel: every layer that reads the data's rows as steps needs "
                                        "one [steps, features] sample");
        }
        rows_as_steps = &edge.rows_as_steps;
    }
    if (!plan_.field_pins.empty() && plan_.field_node_id < 0) {
        throw std::invalid_argument("GraphExecutableModel: the plan has named parts and no node that carries "
                                    "them (field_node_id)");
    }

    bool multi_input_layer = false;
    for (size_t i = 0; i < model_->Size(); ++i) {
        const Module* module = model_->GetModule(i);
        multi_input_layer = multi_input_layer || (module && module->InputCount() > 1);
    }
    // A source with named parts feeds the model by several pins, and several
    // losses each end a branch: never one chain.
    if (graph_op_node_ids_.empty() && !multi_input_layer && plan_.field_pins.empty() && plan_.heads.size() == 1) {
        std::string reason;
        if (!CanRunLinearPlan(plan_, layer_node_ids_, &reason)) {
            throw std::invalid_argument(
                "GraphExecutableModel requires a linear graph plan: " + reason);
        }
    }
    IndexNodeEdges();
    for (const int node_id : graph_op_node_ids_) {
        const auto node = std::find_if(plan_.nodes.begin(), plan_.nodes.end(),
                                       [node_id](const auto& n) { return n.node_id == node_id; });
        if (node == plan_.nodes.end()) {
            throw std::invalid_argument("GraphExecutableModel graph op is not in plan");
        }
        const auto& incoming = node_edges_[static_cast<size_t>(node - plan_.nodes.begin())].incoming;
        if (node->type == gui::NodeType::Split) {
            if (incoming.size() != 1 ||
                node->output_pin_ids.size() != 2) {
                throw std::invalid_argument(
                    "GraphExecutableModel Split needs one input and two outputs");
            }
            continue;
        }
        if (node->type != gui::NodeType::Add &&
            node->type != gui::NodeType::Multiply &&
            node->type != gui::NodeType::Average &&
            node->type != gui::NodeType::Concatenate &&
            node->type != gui::NodeType::TensorCompare &&
            node->type != gui::NodeType::TensorLogicalMask &&
            node->type != gui::NodeType::TensorDot &&
            node->type != gui::NodeType::TensorBatchMatMul) {
            throw std::invalid_argument("GraphExecutableModel unsupported graph op node");
        }
        if (incoming.size() < 2) {
            throw std::invalid_argument(
                "GraphExecutableModel graph op requires at least two inputs");
        }
    }
}

void GraphExecutableModel::IndexNodeEdges() {
    node_edges_ = BuildNodeEdges(plan_);
    for (size_t i = 0; i < plan_.nodes.size(); ++i) {
        const auto& node = plan_.nodes[i];
        size_t layer = 0;
        if (!IsLayerNode(node.node_id, &layer)) continue;
        const Module* module = model_->GetModule(layer);
        if (module && module->InputCount() > 1) {
            auto& incoming = node_edges_[i].incoming;
            incoming = TensorIncomingEdgesByPin(incoming, node);
        }
    }
}

void GraphExecutableModel::RunOnlyPart(CompiledGraphPlan part) {
    for (const auto& node : part.nodes) {
        if (std::none_of(plan_.nodes.begin(), plan_.nodes.end(),
                         [&node](const CompiledGraphNode& n) { return n.node_id == node.node_id; }))
            throw std::invalid_argument("GraphExecutableModel: node " + std::to_string(node.node_id) +
                                        " of the part to run is not in the plan");
    }
    plan_ = std::move(part);
    tensor_cache_.clear();
    data_steps_.reset();
    IndexNodeEdges();
}

void GraphExecutableModel::StopAfterNode(std::optional<int> node_id) {
    stop_after_.reset();
    stop_nodes_.clear();
    if (!node_id) return;
    if (!IsLayerNode(*node_id) && !IsGraphOpNode(*node_id))
        throw std::invalid_argument("the model has no layer of node " + std::to_string(*node_id) + " to stop after");
    stop_after_ = node_id;
    std::vector<int> open{*node_id};
    while (!open.empty()) {
        const int node = open.back();
        open.pop_back();
        if (!stop_nodes_.insert(node).second) continue;
        for (const auto& edge : plan_.edges)
            if (edge.to_node_id == node) open.push_back(edge.from_node_id);
    }
}

bool GraphExecutableModel::CanRunLinearPlan(const CompiledGraphPlan& plan,
                                            const std::vector<int>& layer_node_ids,
                                            std::string* reason) {
    if (!plan.available) {
        SetReason(reason, "plan is not available");
        return false;
    }
    if (plan.data_node_id < 0 || plan.heads.size() != 1 || plan.heads.front().loss_node_id < 0) {
        SetReason(reason, "data or loss node is missing, or the plan has several losses");
        return false;
    }
    const int loss_node_id = plan.heads.front().loss_node_id;
    if (layer_node_ids.empty()) {
        SetReason(reason, "no executable model layers");
        return false;
    }

    std::unordered_set<int> plan_node_ids;
    plan_node_ids.reserve(plan.nodes.size());
    for (const auto& node : plan.nodes) {
        plan_node_ids.insert(node.node_id);
    }
    if (plan_node_ids.count(plan.data_node_id) == 0 ||
        plan_node_ids.count(loss_node_id) == 0) {
        SetReason(reason, "data or loss node is not present in plan nodes");
        return false;
    }
    for (const int node_id : layer_node_ids) {
        if (plan_node_ids.count(node_id) == 0) {
            SetReason(reason, "layer node is not present in plan nodes");
            return false;
        }
    }

    std::unordered_map<int, int> expected_next;
    expected_next.reserve(layer_node_ids.size() + 1);
    expected_next[plan.data_node_id] = layer_node_ids.front();
    for (size_t i = 0; i + 1 < layer_node_ids.size(); ++i) {
        expected_next[layer_node_ids[i]] = layer_node_ids[i + 1];
    }
    expected_next[layer_node_ids.back()] = loss_node_id;

    std::unordered_map<int, int> incoming_count;
    std::unordered_map<int, int> outgoing_count;
    incoming_count.reserve(layer_node_ids.size() + 1);
    outgoing_count.reserve(layer_node_ids.size() + 1);

    for (const auto& edge : plan.edges) {
        if (IsLabelEdge(plan, edge) || IsLossToOptimizerEdge(plan, edge)) {
            continue;
        }

        auto expected = expected_next.find(edge.from_node_id);
        if (expected == expected_next.end() || expected->second != edge.to_node_id) {
            SetReason(reason, "edge does not match the selected linear chain");
            return false;
        }

        ++outgoing_count[edge.from_node_id];
        ++incoming_count[edge.to_node_id];
    }

    for (const int node_id : layer_node_ids) {
        if (incoming_count[node_id] != 1) {
            SetReason(reason, "layer node has zero or multiple tensor inputs");
            return false;
        }
        if (outgoing_count[node_id] != 1) {
            SetReason(reason, "layer node has zero or multiple tensor outputs");
            return false;
        }
    }
    if (outgoing_count[plan.data_node_id] != 1) {
        SetReason(reason, "data node does not feed exactly one model input");
        return false;
    }
    if (incoming_count[loss_node_id] != 1) {
        SetReason(reason, "loss node does not receive exactly one prediction input");
        return false;
    }

    return true;
}

namespace {

// Per-layer durations for profiling (TOFIX118 P8), reported through the
// backend debug hook like SequentialModel's; free when nothing listens.
void TraceLayer(const char* stage, size_t index, Module& module,
                std::chrono::steady_clock::time_point start) {
    if (!BackendDebugHooks::HasDebugEventCallback()) return;
    TrainingProfileStageFence();
    const float duration_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::ostringstream message;
    message << "layer=" << index << " name=" << module.GetName() << " duration_ms=" << duration_ms;
    BackendDebugHooks::EmitDebugEvent(stage, message.str());
}

}  // namespace

void GraphExecutableModel::ObserveLayer(size_t module_index, const Tensor& input, const Tensor& output,
                                        std::chrono::steady_clock::time_point start) const {
    if (!layer_forward_observer_) return;
    layer_forward_observer_(
        module_index, input, output,
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count());
}

Tensor GraphExecutableModel::Forward(const Tensor& input) {
    // A source with named parts gives each part on its own pin
    // (ForwardFields); one tensor would reach every pin.
    if (!plan_.field_pins.empty()) {
        throw std::runtime_error("this model reads the named parts of its Data Input (" + FieldPinNames(plan_) +
                                 "): it runs on a batch of those parts, not on one tensor");
    }
    ReadSequenceLengthsFromInput(input);
    tensor_cache_.clear();
    data_steps_.reset();
    // The forward's one copy of the batch, shared by every pin it leaves by
    const CachedTensor batch = std::make_shared<const Tensor>(input.Clone());
    ShareTensor(plan_.data_node_id, plan_.data_pin_id, batch);
    // A Data Input built in the Engine has one Dataset pin (no Tensor "Data"
    // pin): the batch leaves it on every pin that is not its labels, and the
    // data steps after it hand it on.
    for (const auto& edge : plan_.edges) {
        if (edge.from_node_id == plan_.data_node_id && !IsLabelEdge(plan_, edge) && !FeedsLossTargets(plan_, edge)) {
            ShareTensor(plan_.data_node_id, edge.from_pin_id, batch);
        }
    }
    return RunPlan();
}

Tensor GraphExecutableModel::ForwardFields(const Batch& batch) {
    if (plan_.field_pins.empty()) return IExecutableModel::ForwardFields(batch);
    // Each padded part's lengths come with the step (ForwardStep): a model
    // that reads them has no pad id to count them from its ids.
    if (!lengths_given_ && ReadsSequenceLengths()) {
        throw std::runtime_error("this model reads each named part's lengths, and this forward was given none: "
                                 "it runs in training, Run Test and validation only");
    }
    lengths_given_ = false;
    tensor_cache_.clear();
    // Each part bound as an input on the pin it leaves by, one copy
    // per forward, shared by the data steps after it (the feature node hands
    // the audio on). The Dataset pin and an unwired or target part carry
    // nothing.
    for (const CompiledFieldPin& pin : plan_.field_pins) {
        if (pin.role != FieldRole::Input) continue;
        const BatchField* field = batch.FindField(pin.name);
        if (!field) {
            throw std::runtime_error("the batch has no '" + pin.name + "' part, which the model reads on the " +
                                     pin.name + " pin (the batch has " + BatchShapesText(batch) + ")");
        }
        ShareTensor(plan_.NodeOf(pin), pin.pin_id, std::make_shared<const Tensor>(field->values.Clone()));
    }
    return RunPlan();
}

Tensor GraphExecutableModel::RunPlan() {
    for (size_t pos = 0; pos < plan_.nodes.size(); ++pos) {
        const auto& node = plan_.nodes[pos];
        const auto& incoming = node_edges_[pos].incoming;
        // A node that carries parts holds what ForwardFields gave on its
        // pins: a data step's hand-on never runs there.
        if (node.node_id == plan_.data_node_id || plan_.CarriesFields(node.node_id) ||
            plan_.IsLossNode(node.node_id) ||
            node.node_id == plan_.optimizer_node_id) {
            continue;
        }
        if (stop_after_ && !stop_nodes_.count(node.node_id)) continue;

        size_t module_index = 0;
        Tensor output;
        bool executed = false;

        const bool has_module = IsLayerNode(node.node_id, &module_index);
        if (has_module) {
            Module* module = model_->GetModule(module_index);
            if (!module) {
                throw std::runtime_error("GraphExecutableModel missing module for node " +
                                         std::to_string(node.node_id));
            }

            if (module->InputCount() > 1) {
                // One tensor per input pin, in pin order.
                std::vector<Tensor> inputs;
                RequireLayerInputs(incoming, node.node_id);
                inputs.reserve(incoming.size());
                for (const auto& edge : incoming) {
                    if (UnwiredOptionalInput(edge)) {
                        inputs.emplace_back();
                        continue;
                    }
                    const Tensor* input_tensor = FindCachedTensor(edge.from_node_id, edge.from_pin_id);
                    if (!input_tensor) {
                        throw std::runtime_error("GraphExecutableModel missing cached input tensor");
                    }
                    inputs.push_back(*input_tensor);
                }
                const auto layer_start = std::chrono::steady_clock::now();
                output = module->ForwardInputs(inputs);
                TraceLayer("ModelForward", module_index, *module, layer_start);
                ObserveLayer(module_index, inputs.front(), output, layer_start);
                // A Length Regulator's frames' lengths to the layers after it.
                HandOnMadeSequenceLengths(module_index);
                executed = true;
            } else {
            if (incoming.size() != 1) {
                throw std::runtime_error(
                    "GraphExecutableModel layer node requires exactly one input");
            }
            const Tensor& input_tensor = InputOver(incoming.front());
            const auto layer_start = std::chrono::steady_clock::now();
            output = module->Forward(input_tensor);
            TraceLayer("ModelForward", module_index, *module, layer_start);
            ObserveLayer(module_index, input_tensor, output, layer_start);
            executed = true;
            }
        } else if (IsGraphOpNode(node.node_id)) {
            std::vector<const Tensor*> inputs;
            inputs.reserve(incoming.size());
            for (const auto& edge : incoming) {
                const Tensor* input_tensor =
                    FindCachedTensor(edge.from_node_id, edge.from_pin_id);
                if (!input_tensor) {
                    throw std::runtime_error("GraphExecutableModel missing merge input tensor");
                }
                inputs.push_back(input_tensor);
            }
            if (node.type == gui::NodeType::Split) {
                const auto pieces = inputs.front()->Split(
                    SplitSizes(node, *inputs.front()), SplitAxis(node, *inputs.front()));
                if (capture_observer_)
                    (*capture_observer_)(node, std::nullopt, incoming, -1, pieces.data(), pieces.size());
                for (size_t i = 0; i < pieces.size(); ++i) {
                    CacheTensor(node.node_id, node.output_pin_ids[i], pieces[i]);
                }
                continue;
            }
            if (node.type == gui::NodeType::Concatenate) {
                output = RunConcatForward(node, inputs);
            } else if (node.type == gui::NodeType::TensorCompare ||
                       node.type == gui::NodeType::TensorLogicalMask) {
                output = RunMaskForward(node, inputs);
            } else if (node.type == gui::NodeType::TensorDot || node.type == gui::NodeType::TensorBatchMatMul) {
                output = RunLinalgForward(node, inputs);
            } else {
                output = RunMergeForward(node.type, inputs);
            }
            executed = true;
        } else {
            // A data step between the data node and the layers (Data Split,
            // Data Loader) hands the batch on: the layers read it from the
            // step's output pins. Without this a graph whose loader fed more
            // than one layer stopped with "missing cached input tensor".
            const CachedTensor passed = incoming.size() == 1
                                            ? FindSharedTensor(incoming.front().from_node_id, incoming.front().from_pin_id)
                                            : nullptr;
            if (passed) {
                for (const auto& edge : plan_.edges) {
                    if (edge.from_node_id == node.node_id && !FeedsLossTargets(plan_, edge)) {
                        ShareTensor(node.node_id, edge.from_pin_id, passed);
                    }
                }
            }
            continue;
        }

        if (!executed) {
            continue;
        }

        const int output_pin_id = node_edges_[pos].output_pin;
        if (capture_observer_)
            (*capture_observer_)(node, has_module ? std::optional<size_t>(module_index) : std::nullopt,
                                 incoming, output_pin_id, &output, 1);
        if (output_pin_id >= 0) {
            CacheTensor(node.node_id, output_pin_id, output);
        }
        BoundKeptDeviceMemory();
        if (stop_after_ == node.node_id) return output;
    }
    if (stop_after_)
        throw std::runtime_error("GraphExecutableModel: node " + std::to_string(*stop_after_) + " made no output");

    // Every head's prediction, kept on its loss's Predictions pin (no copy:
    // the pin shares the tensor); the forward returns the first's.
    for (const CompiledLossHead& head : plan_.heads) {
        const CompiledGraphEdge* prediction_edge = PredictionEdge(plan_, head);
        if (!prediction_edge) {
            throw std::runtime_error("GraphExecutableModel missing prediction edge");
        }
        CachedTensor prediction = FindSharedTensor(prediction_edge->from_node_id, prediction_edge->from_pin_id);
        if (!prediction) {
            throw std::runtime_error("GraphExecutableModel missing prediction tensor");
        }
        ShareTensor(head.loss_node_id, head.prediction_pin_id, std::move(prediction));
    }
    return Prediction(0);
}

Tensor GraphExecutableModel::Prediction(size_t head) const {
    if (head >= plan_.heads.size()) {
        throw std::out_of_range("GraphExecutableModel has " + std::to_string(plan_.heads.size()) +
                                " heads, not head " + std::to_string(head));
    }
    const CachedTensor prediction =
        FindSharedTensor(plan_.heads[head].loss_node_id, plan_.heads[head].prediction_pin_id);
    if (!prediction) {
        throw std::runtime_error("GraphExecutableModel has no prediction before a forward");
    }
    return prediction->Clone();
}

Tensor GraphExecutableModel::OutputOf(int node_id, int pin_id) const {
    const CachedTensor output = FindSharedTensor(node_id, pin_id);
    if (!output) {
        throw std::runtime_error("GraphExecutableModel has no output of node " + std::to_string(node_id) + " (pin " +
                                 std::to_string(pin_id) + ") from the last forward");
    }
    return output->Clone();
}

Tensor GraphExecutableModel::Backward(const Tensor& grad_output) {
    return BackwardHeads({grad_output});
}

Tensor GraphExecutableModel::BackwardHeads(const std::vector<Tensor>& head_gradients) {
    if (head_gradients.size() > plan_.heads.size()) {
        throw std::invalid_argument("GraphExecutableModel has " + std::to_string(plan_.heads.size()) +
                                    " heads and was given " + std::to_string(head_gradients.size()) + " gradients");
    }
    // Each head's gradient seeds the pin its prediction leaves by; the walk
    // below runs once and sums what reaches each node from its consumers, so
    // a layer two heads share runs its backward once with their sum.
    std::map<PinKey, Tensor> pin_grads;
    const Tensor* like = nullptr;
    for (size_t i = 0; i < head_gradients.size(); ++i) {
        // No gradient for this head (an empty Tensor: its element count is 1).
        if (NoGradient(head_gradients[i])) continue;
        const CompiledGraphEdge* prediction_edge = PredictionEdge(plan_, plan_.heads[i]);
        if (!prediction_edge) {
            throw std::runtime_error("GraphExecutableModel missing prediction edge");
        }
        AccumulatePinGrad(pin_grads, prediction_edge->from_node_id, prediction_edge->from_pin_id,
                          head_gradients[i]);
        if (!like) like = &head_gradients[i];
    }
    if (!like) throw std::invalid_argument("GraphExecutableModel backward was given no gradient");
    // The gradients of the layers that read the data's rows as steps, summed
    // in the steps' layout [N, L, C] and turned back once at the end.
    std::optional<Tensor> steps_grad;
    backward_ran_ = true;
    backward_reached_.clear();
    // The nodes with a layer that trains at them or before them: a gradient
    // for any other ends unused when the input's is not wanted.
    const bool stops_early = MayStopEarly();
    std::set<int> needed;
    for (size_t pos = 0; stops_early && pos < plan_.nodes.size(); ++pos) {
        const int id = plan_.nodes[pos].node_id;
        size_t layer = 0;
        const bool trains = IsLayerNode(id, &layer) && model_->GetModule(layer) && Trains(*model_->GetModule(layer));
        const auto& incoming = node_edges_[pos].incoming;
        if (trains || std::any_of(incoming.begin(), incoming.end(),
                                  [&](const auto& edge) { return needed.count(edge.from_node_id) > 0; }))
            needed.insert(id);
    }

    for (size_t pos = plan_.nodes.size(); pos > 0; --pos) {
        const auto& node = plan_.nodes[pos - 1];
        // A part's gradient stays at its pin: the parts' shapes differ
        // (text, audio), and nothing before them trains.
        if (plan_.CarriesFields(node.node_id)) continue;
        // The gradients that reached this node's output pins.
        const auto first = pin_grads.lower_bound({node.node_id, (std::numeric_limits<int>::min)()});
        if (first == pin_grads.end() || first->first.first != node.node_id) {
            continue;
        }
        if (stops_early && needed.count(node.node_id) == 0) continue;  // a head on frozen layers alone

        const auto& incoming = node_edges_[pos - 1].incoming;
        auto returned = [&](size_t slot, const Tensor* value, int axis = -1, const char* note = "") {
            const auto& edge = incoming[slot];
            if (history_) history_->Graph(node.node_id, edge.to_pin_id, static_cast<int>(slot), true,
                                          edge.from_node_id, edge.from_pin_id, value, axis, note);
            if (!value || (stops_early && needed.count(edge.from_node_id) == 0)) return;
            if (edge.rows_as_steps.empty())
                AccumulatePinGrad(pin_grads, edge.from_node_id, edge.from_pin_id, *value);
            else
                steps_grad = steps_grad ? *steps_grad + *value : value->Clone();
        };
        if (node.type == gui::NodeType::Split && IsGraphOpNode(node.node_id)) {
            // Concatenate the branch gradients back, in output order; an
            // unused branch gives zeros.
            std::vector<const Tensor*> pin_grad(node.output_pin_ids.size(), nullptr);
            for (size_t i = 0; i < node.output_pin_ids.size(); ++i) {
                auto found = pin_grads.find({node.node_id, node.output_pin_ids[i]});
                if (found != pin_grads.end()) {
                    pin_grad[i] = &found->second;
                }
            }
            const Tensor* input_tensor = FindCachedTensor(incoming.front().from_node_id,
                                                          incoming.front().from_pin_id);
            if (!input_tensor) {
                throw std::runtime_error(
                    "GraphExecutableModel missing Split input tensor for backward");
            }
            std::vector<Tensor> pieces;
            pieces.reserve(pin_grad.size());
            for (size_t i = 0; i < pin_grad.size(); ++i) {
                if (pin_grad[i]) {
                    pieces.push_back(pin_grad[i]->Clone());
                    continue;
                }
                const Tensor* forward =
                    FindCachedTensor(node.node_id, node.output_pin_ids[i]);
                if (!forward) {
                    throw std::runtime_error(
                        "GraphExecutableModel missing Split output for backward");
                }
                pieces.push_back(Tensor::Zeros(forward->Shape(), forward->GetDataType()));
            }
            const int axis = SplitAxis(node, *input_tensor);
            if (history_) for (size_t i = 0; i < pieces.size(); ++i)
                history_->Graph(node.node_id, node.output_pin_ids[i], static_cast<int>(i), false, -1, -1,
                                &pieces[i], axis, pin_grad[i] ? "" : "Unused output, zero fill");
            const auto joined = Tensor::Cat(pieces, axis);
            returned(0, &joined, axis);
            continue;
        }

        // A single-output node: the summed gradients of its consumers.
        Tensor grad = first->second.Clone();
        for (auto next = std::next(first);
             next != pin_grads.end() && next->first.first == node.node_id; ++next) {
            grad = grad + next->second;
        }

        const int join_axis = history_ && node.type == gui::NodeType::Concatenate
            ? (GraphOpConcatDim(node) < 0 ? static_cast<int>(grad.Shape().size()) : 0) + GraphOpConcatDim(node) : -1;
        if (history_) history_->Graph(node.node_id, first->first.second, 0, false, -1, -1, &grad, join_axis);
        size_t module_index = 0;
        BoundKeptDeviceMemory();
        if (IsLayerNode(node.node_id, &module_index)) {
            Module* module = model_->GetModule(module_index);
            if (!module) {
                throw std::runtime_error("GraphExecutableModel missing module for node " +
                                         std::to_string(node.node_id));
            }
            if (layer_backward_observer_) layer_backward_observer_(module_index, grad);
            backward_reached_.insert(module_index);
            if (module->InputCount() > 1) {
                // One gradient per input pin; inputs fed from the same output
                // (Key = Value) sum in the pin gradients.
                RequireLayerInputs(incoming, node.node_id);
                const auto layer_start = std::chrono::steady_clock::now();
                const std::vector<Tensor> input_grads = module->BackwardInputs(grad);
                if (!module->IsTrainable()) ReleaseModuleGradients(*module);
                TraceLayer("ModelBackward", module_index, *module, layer_start);
                if (input_grads.size() != incoming.size()) {
                    throw std::runtime_error("GraphExecutableModel: a multi-input layer returned " +
                                             std::to_string(input_grads.size()) + " gradients for " +
                                             std::to_string(incoming.size()) + " inputs");
                }
                for (size_t i = 0; i < incoming.size(); ++i) {
                    // No gradient for an unwired pin, nor where the layer
                    // gives none (a Length Regulator's durations).
                    if (UnwiredOptionalInput(incoming[i])) returned(i, nullptr, -1, "Unwired");
                    else if (NoGradient(input_grads[i])) returned(i, nullptr, -1, "No derivative");
                    else returned(i, &input_grads[i]);
                }
                continue;
            }
            if (incoming.size() != 1) {
                throw std::runtime_error(
                    "GraphExecutableModel layer node requires exactly one input");
            }
            const auto layer_start = std::chrono::steady_clock::now();
            Tensor input_grad = module->Backward(grad);
            if (!module->IsTrainable()) ReleaseModuleGradients(*module);
            TraceLayer("ModelBackward", module_index, *module, layer_start);
            returned(0, &input_grad);
        } else if (IsGraphOpNode(node.node_id)) {
            std::vector<const Tensor*> inputs;
            inputs.reserve(incoming.size());
            for (const auto& edge : incoming) {
                const Tensor* input_tensor =
                    FindCachedTensor(edge.from_node_id, edge.from_pin_id);
                if (!input_tensor) {
                    throw std::runtime_error(
                        "GraphExecutableModel missing merge input tensor for backward");
                }
                inputs.push_back(input_tensor);
            }
            std::vector<Tensor> input_grads;
            if (node.type == gui::NodeType::Concatenate) {
                input_grads = RunConcatBackward(node, inputs, grad);
            } else if (node.type == gui::NodeType::TensorCompare ||
                       node.type == gui::NodeType::TensorLogicalMask) {
                input_grads = RunMaskBackward(inputs, grad);
            } else if (node.type == gui::NodeType::TensorDot || node.type == gui::NodeType::TensorBatchMatMul) {
                input_grads = RunLinalgBackward(node, inputs, grad);
            } else {
                input_grads = RunMergeBackward(node.type, inputs, grad);
            }
            for (size_t i = 0; i < incoming.size(); ++i) {
                returned(i, &input_grads[i], join_axis);
            }
        } else if (incoming.size() == 1) {
            // A data step passed the batch on unchanged: so does its gradient.
            returned(0, &grad);
        }
    }

    if (stops_early) return Tensor();
    // The input gradient: what reached the data node's pins (its Data pin, or
    // the Dataset pin of a Data Input built in the Engine).
    auto data_grad = pin_grads.find({plan_.data_node_id, plan_.data_pin_id});
    if (data_grad == pin_grads.end()) {
        data_grad = pin_grads.lower_bound({plan_.data_node_id, (std::numeric_limits<int>::min)()});
        if (data_grad != pin_grads.end() && data_grad->first.first != plan_.data_node_id) data_grad = pin_grads.end();
    }
    if (steps_grad) {
        const Tensor turned = StepsAsRows(*steps_grad, data_rows_shape_);
        return data_grad != pin_grads.end() ? data_grad->second + turned : turned;
    }
    return data_grad != pin_grads.end() ? data_grad->second.Clone()
                                        : Tensor::Zeros(like->Shape(), like->GetDataType());
}

void GraphExecutableModel::SetTraining(bool training) {
    model_->SetTraining(training);
}

std::map<std::string, Tensor> GraphExecutableModel::GetParameters() {
    return model_->GetParameters();
}

void GraphExecutableModel::SetParameters(const std::map<std::string, Tensor>& params) {
    model_->SetParameters(params);
}

std::vector<ModelStateEntry> GraphExecutableModel::GetState() {
    return model_->GetState();
}

std::map<std::string, Tensor> GraphExecutableModel::GetGradients() {
    std::map<std::string, Tensor> gradients = model_->GetGradients();
    if (!backward_ran_) return gradients;
    // SequentialModel names a module's gradients "layer<index>.<name>": the
    // modules the last backward did not reach have none this step.
    for (auto it = gradients.begin(); it != gradients.end();) {
        const std::string& key = it->first;
        const size_t dot = key.find('.');
        size_t index = 0;
        bool named = key.rfind("layer", 0) == 0 && dot != std::string::npos && dot > 5;
        for (size_t i = 5; named && i < dot; ++i) {
            if (key[i] < '0' || key[i] > '9') named = false;
            else index = index * 10 + static_cast<size_t>(key[i] - '0');
        }
        if (named && backward_reached_.count(index) == 0) it = gradients.erase(it);
        else ++it;
    }
    return gradients;
}

void GraphExecutableModel::UpdateParameters(Optimizer* optimizer) {
    model_->UpdateParameters(optimizer);
}

bool GraphExecutableModel::IsLayerNode(int node_id, size_t* module_index) const {
    for (size_t i = 0; i < layer_node_ids_.size(); ++i) {
        if (layer_node_ids_[i] == node_id) {
            if (module_index) {
                *module_index = i;
            }
            return true;
        }
    }
    return false;
}

bool GraphExecutableModel::IsGraphOpNode(int node_id) const {
    return std::find(graph_op_node_ids_.begin(),
                     graph_op_node_ids_.end(),
                     node_id) != graph_op_node_ids_.end();
}

const Tensor* GraphExecutableModel::FindCachedTensor(int node_id, int pin_id) const {
    return FindSharedTensor(node_id, pin_id).get();
}

const Tensor& GraphExecutableModel::InputOver(const CompiledGraphEdge& edge) {
    const Tensor* pin = FindCachedTensor(edge.from_node_id, edge.from_pin_id);
    if (!pin) throw std::runtime_error("GraphExecutableModel missing cached input tensor");
    if (edge.rows_as_steps.empty()) return *pin;
    if (!data_steps_) {
        data_steps_ = std::make_shared<const Tensor>(RowsAsSteps(*pin, edge.rows_as_steps));
        data_rows_shape_ = pin->Shape();
    }
    return *data_steps_;
}

GraphExecutableModel::CachedTensor GraphExecutableModel::FindSharedTensor(int node_id, int pin_id) const {
    const auto it = tensor_cache_.find({node_id, pin_id});
    return it != tensor_cache_.end() ? it->second : nullptr;
}

void GraphExecutableModel::CacheTensor(int node_id, int pin_id, const Tensor& tensor) {
    ShareTensor(node_id, pin_id, std::make_shared<const Tensor>(tensor.Clone()));
}

void GraphExecutableModel::ShareTensor(int node_id, int pin_id, CachedTensor tensor) {
    if (node_id < 0 || pin_id < 0) {
        return;
    }
    tensor_cache_.insert_or_assign({node_id, pin_id}, std::move(tensor));
}

} // namespace cyxwiz
