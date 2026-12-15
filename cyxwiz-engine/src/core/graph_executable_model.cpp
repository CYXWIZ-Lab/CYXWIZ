#include "graph_executable_model.h"
#include "training_profile_fence.h"

#include <cyxwiz/debug_hooks.h>

#include <chrono>
#include <sstream>

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz {

namespace {

bool IsLabelEdge(const CompiledGraphPlan& plan, const CompiledGraphEdge& edge) {
    return edge.from_node_id == plan.data_node_id &&
           edge.from_pin_id == plan.label_pin_id &&
           edge.to_node_id == plan.loss_node_id &&
           edge.to_pin_id == plan.label_target_pin_id;
}

// The labels a data step hands to the loss's Targets pin.
bool FeedsLossTargets(const CompiledGraphPlan& plan, const CompiledGraphEdge& edge) {
    return edge.to_node_id == plan.loss_node_id && edge.to_pin_id == plan.label_target_pin_id;
}

bool IsLossToOptimizerEdge(const CompiledGraphPlan& plan,
                           const CompiledGraphEdge& edge) {
    return plan.optimizer_node_id >= 0 &&
           edge.from_node_id == plan.loss_node_id &&
           edge.from_pin_id == plan.loss_output_pin_id &&
           edge.to_node_id == plan.optimizer_node_id;
}

void SetReason(std::string* reason, const std::string& value) {
    if (reason) {
        *reason = value;
    }
}

int OutputPinForNode(const CompiledGraphPlan& plan, int node_id) {
    for (const auto& edge : plan.edges) {
        if (edge.from_node_id == node_id &&
            !IsLabelEdge(plan, edge) &&
            !IsLossToOptimizerEdge(plan, edge)) {
            return edge.from_pin_id;
        }
    }
    return -1;
}

std::vector<CompiledGraphEdge> TensorIncomingEdges(const CompiledGraphPlan& plan,
                                                   int node_id) {
    std::vector<CompiledGraphEdge> edges;
    for (const auto& edge : plan.edges) {
        if (edge.to_node_id == node_id &&
            !IsLabelEdge(plan, edge) &&
            !IsLossToOptimizerEdge(plan, edge)) {
            edges.push_back(edge);
        }
    }
    return edges;
}

// The node's incoming tensor edges ordered by the input pin they reach (the
// order the compiler's shape pass uses), not by link creation order;
// unconnected optional pins are skipped.
std::vector<CompiledGraphEdge> TensorIncomingEdgesInPinOrder(const CompiledGraphPlan& plan,
                                                             const CompiledGraphNode& node) {
    auto edges = TensorIncomingEdges(plan, node.node_id);
    const auto pin_index = [&node](int pin_id) {
        const auto found = std::find(node.input_pin_ids.begin(), node.input_pin_ids.end(), pin_id);
        return found == node.input_pin_ids.end() ? node.input_pin_ids.size()
                                                 : static_cast<size_t>(found - node.input_pin_ids.begin());
    };
    std::stable_sort(edges.begin(), edges.end(), [&](const CompiledGraphEdge& a, const CompiledGraphEdge& b) {
        return pin_index(a.to_pin_id) < pin_index(b.to_pin_id);
    });
    return edges;
}

// The edge into each input pin of a node, in pin order (not link order):
// what a multi-input layer (Cross Attention) needs to tell its inputs apart.
std::vector<CompiledGraphEdge> TensorIncomingEdgesByPin(const CompiledGraphPlan& plan,
                                                        const CompiledGraphNode& node) {
    const auto incoming = TensorIncomingEdges(plan, node.node_id);
    std::vector<CompiledGraphEdge> edges;
    edges.reserve(node.input_pin_ids.size());
    for (int pin_id : node.input_pin_ids) {
        const auto found = std::find_if(incoming.begin(), incoming.end(),
                                        [pin_id](const CompiledGraphEdge& edge) { return edge.to_pin_id == pin_id; });
        if (found == incoming.end()) {
            throw std::runtime_error("GraphExecutableModel layer node " + std::to_string(node.node_id) +
                                     " has an unconnected input");
        }
        edges.push_back(*found);
    }
    return edges;
}

const CompiledGraphNode* FindPlanNode(const CompiledGraphPlan& plan, int node_id) {
    for (const auto& node : plan.nodes) {
        if (node.node_id == node_id) {
            return &node;
        }
    }
    return nullptr;
}

const CompiledGraphEdge* PredictionEdge(const CompiledGraphPlan& plan) {
    for (const auto& edge : plan.edges) {
        if (edge.to_node_id == plan.loss_node_id &&
            edge.to_pin_id == plan.prediction_pin_id) {
            return &edge;
        }
    }
    return nullptr;
}

void RequireSameShape(const Tensor& left,
                      const Tensor& right,
                      const char* context) {
    if (left.Shape() != right.Shape()) {
        throw std::runtime_error(std::string(context) +
                                 ": tensor shapes must match exactly");
    }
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
    for (size_t i = 1; i < inputs.size(); ++i) {
        RequireSameShape(*inputs.front(), *inputs[i], "GraphExecutableModel merge forward");
    }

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
            grads.push_back(grad_output.Clone());
        }
        return grads;
    }
    if (type == gui::NodeType::Average) {
        const float scale = 1.0f / static_cast<float>(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            grads.push_back(grad_output * scale);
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
            grads.push_back(std::move(grad));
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
    if (!plan_.available || plan_.data_node_id < 0 || plan_.loss_node_id < 0) {
        throw std::invalid_argument(
            "GraphExecutableModel requires an available data-to-loss graph plan");
    }

    bool multi_input_layer = false;
    for (size_t i = 0; i < model_->Size(); ++i) {
        const Module* module = model_->GetModule(i);
        multi_input_layer = multi_input_layer || (module && module->InputCount() > 1);
    }
    if (graph_op_node_ids_.empty() && !multi_input_layer) {
        std::string reason;
        if (!CanRunLinearPlan(plan_, layer_node_ids_, &reason)) {
            throw std::invalid_argument(
                "GraphExecutableModel requires a linear graph plan: " + reason);
        }
    }
    for (const int node_id : graph_op_node_ids_) {
        const CompiledGraphNode* node = FindPlanNode(plan_, node_id);
        if (!node) {
            throw std::invalid_argument("GraphExecutableModel graph op is not in plan");
        }
        if (node->type == gui::NodeType::Split) {
            if (TensorIncomingEdges(plan_, node_id).size() != 1 ||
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
        if (TensorIncomingEdges(plan_, node_id).size() < 2) {
            throw std::invalid_argument(
                "GraphExecutableModel graph op requires at least two inputs");
        }
    }
}

bool GraphExecutableModel::CanRunLinearPlan(const CompiledGraphPlan& plan,
                                            const std::vector<int>& layer_node_ids,
                                            std::string* reason) {
    if (!plan.available) {
        SetReason(reason, "plan is not available");
        return false;
    }
    if (plan.data_node_id < 0 || plan.loss_node_id < 0) {
        SetReason(reason, "data or loss node is missing");
        return false;
    }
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
        plan_node_ids.count(plan.loss_node_id) == 0) {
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
    expected_next[layer_node_ids.back()] = plan.loss_node_id;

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
    if (incoming_count[plan.loss_node_id] != 1) {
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
    ReadSequenceLengthsFromInput(input);
    tensor_cache_.clear();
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

    for (const auto& node : plan_.nodes) {
        if (node.node_id == plan_.data_node_id ||
            node.node_id == plan_.loss_node_id ||
            node.node_id == plan_.optimizer_node_id) {
            continue;
        }

        size_t module_index = 0;
        Tensor output;
        bool executed = false;

        if (IsLayerNode(node.node_id, &module_index)) {
            Module* module = model_->GetModule(module_index);
            if (!module) {
                throw std::runtime_error("GraphExecutableModel missing module for node " +
                                         std::to_string(node.node_id));
            }

            if (module->InputCount() > 1) {
                // One tensor per input pin, in pin order.
                std::vector<Tensor> inputs;
                for (const auto& edge : TensorIncomingEdgesByPin(plan_, node)) {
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
                executed = true;
            } else {
            const auto incoming = TensorIncomingEdges(plan_, node.node_id);
            if (incoming.size() != 1) {
                throw std::runtime_error(
                    "GraphExecutableModel layer node requires exactly one input");
            }
            const Tensor* input_tensor =
                FindCachedTensor(incoming.front().from_node_id,
                                 incoming.front().from_pin_id);
            if (!input_tensor) {
                throw std::runtime_error("GraphExecutableModel missing cached input tensor");
            }
            const auto layer_start = std::chrono::steady_clock::now();
            output = module->Forward(*input_tensor);
            TraceLayer("ModelForward", module_index, *module, layer_start);
            ObserveLayer(module_index, *input_tensor, output, layer_start);
            executed = true;
            }
        } else if (IsGraphOpNode(node.node_id)) {
            const auto incoming = TensorIncomingEdgesInPinOrder(plan_, node);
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
            const auto incoming = TensorIncomingEdges(plan_, node.node_id);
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

        const int output_pin_id = OutputPinForNode(plan_, node.node_id);
        if (output_pin_id >= 0) {
            CacheTensor(node.node_id, output_pin_id, output);
        }
    }

    const CompiledGraphEdge* prediction_edge = PredictionEdge(plan_);
    if (!prediction_edge) {
        throw std::runtime_error("GraphExecutableModel missing prediction edge");
    }
    const CachedTensor prediction =
        FindSharedTensor(prediction_edge->from_node_id, prediction_edge->from_pin_id);
    if (!prediction) {
        throw std::runtime_error("GraphExecutableModel missing prediction tensor");
    }

    ShareTensor(plan_.loss_node_id, plan_.prediction_pin_id, prediction);
    return prediction->Clone();
}

Tensor GraphExecutableModel::Backward(const Tensor& grad_output) {
    const CompiledGraphEdge* prediction_edge = PredictionEdge(plan_);
    if (!prediction_edge) {
        throw std::runtime_error("GraphExecutableModel missing prediction edge");
    }

    std::map<PinKey, Tensor> pin_grads;
    AccumulatePinGrad(pin_grads, prediction_edge->from_node_id,
                      prediction_edge->from_pin_id, grad_output);

    for (auto it = plan_.nodes.rbegin(); it != plan_.nodes.rend(); ++it) {
        const auto& node = *it;
        // The gradients that reached this node's output pins.
        const auto first = pin_grads.lower_bound({node.node_id, (std::numeric_limits<int>::min)()});
        if (first == pin_grads.end() || first->first.first != node.node_id) {
            continue;
        }

        const auto incoming = TensorIncomingEdgesInPinOrder(plan_, node);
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
            AccumulatePinGrad(pin_grads, incoming.front().from_node_id,
                              incoming.front().from_pin_id,
                              Tensor::Cat(pieces, SplitAxis(node, *input_tensor)));
            continue;
        }

        // A single-output node: the summed gradients of its consumers.
        Tensor grad = first->second.Clone();
        for (auto next = std::next(first);
             next != pin_grads.end() && next->first.first == node.node_id; ++next) {
            grad = grad + next->second;
        }

        size_t module_index = 0;
        if (IsLayerNode(node.node_id, &module_index)) {
            Module* module = model_->GetModule(module_index);
            if (!module) {
                throw std::runtime_error("GraphExecutableModel missing module for node " +
                                         std::to_string(node.node_id));
            }
            if (layer_backward_observer_) layer_backward_observer_(module_index, grad);
            if (module->InputCount() > 1) {
                // One gradient per input pin; inputs fed from the same output
                // (Key = Value) sum in the pin gradients.
                const auto edges = TensorIncomingEdgesByPin(plan_, node);
                const auto layer_start = std::chrono::steady_clock::now();
                const std::vector<Tensor> input_grads = module->BackwardInputs(grad);
                TraceLayer("ModelBackward", module_index, *module, layer_start);
                if (input_grads.size() != edges.size()) {
                    throw std::runtime_error("GraphExecutableModel: a multi-input layer returned " +
                                             std::to_string(input_grads.size()) + " gradients for " +
                                             std::to_string(edges.size()) + " inputs");
                }
                for (size_t i = 0; i < edges.size(); ++i) {
                    AccumulatePinGrad(pin_grads, edges[i].from_node_id, edges[i].from_pin_id, input_grads[i]);
                }
                continue;
            }
            if (incoming.size() != 1) {
                throw std::runtime_error(
                    "GraphExecutableModel layer node requires exactly one input");
            }
            const auto layer_start = std::chrono::steady_clock::now();
            Tensor input_grad = module->Backward(grad);
            TraceLayer("ModelBackward", module_index, *module, layer_start);
            AccumulatePinGrad(pin_grads, incoming.front().from_node_id,
                              incoming.front().from_pin_id, input_grad);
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
                AccumulatePinGrad(pin_grads, incoming[i].from_node_id,
                                  incoming[i].from_pin_id, input_grads[i]);
            }
        } else if (incoming.size() == 1) {
            // A data step passed the batch on unchanged: so does its gradient.
            AccumulatePinGrad(pin_grads, incoming.front().from_node_id, incoming.front().from_pin_id, grad);
        }
    }

    // The input gradient: what reached the data node's pins (its Data pin, or
    // the Dataset pin of a Data Input built in the Engine).
    auto data_grad = pin_grads.find({plan_.data_node_id, plan_.data_pin_id});
    if (data_grad == pin_grads.end()) {
        data_grad = pin_grads.lower_bound({plan_.data_node_id, (std::numeric_limits<int>::min)()});
        if (data_grad != pin_grads.end() && data_grad->first.first != plan_.data_node_id) data_grad = pin_grads.end();
    }
    return data_grad != pin_grads.end() ? data_grad->second.Clone()
                                        : Tensor::Zeros(grad_output.Shape(),
                                                        grad_output.GetDataType());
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

std::map<std::string, Tensor> GraphExecutableModel::GetGradients() {
    return model_->GetGradients();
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
