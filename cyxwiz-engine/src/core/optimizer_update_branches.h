#pragma once

#include "backward_history.h"
#include "debug_host_read.h"
#include "graph_executable_model.h"
#include "training_pass.h"
#include "update_history.h"
#include "algorithms/arrayfire_matmul.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

namespace cyxwiz::update_history {

// The training backward already returns each consumer's weighted derivative
// before summing it into the shared pin. Observe that return exactly once.
// Never run another backward, keep a training tensor or save source rows.
class BranchCollector {
public:
    static std::unique_ptr<BranchCollector> Start(IExecutableModel& model, const RunObjective& objective,
                                                   Step* update) noexcept {
        if (!update || objective.Count() < 2) return {};
        Timer time{*update};
        try {
            auto* graph = dynamic_cast<GraphExecutableModel*>(&model);
            if (!graph || graph->HeadCount() != objective.Count() || objective.Count() > kHeads ||
                graph->Plan().nodes.size() > 512 || graph->Plan().edges.size() > 1024) {
                update->branch_note = "No bounded graph plan matching the loss heads.";
                return {};
            }
            auto collector = std::make_unique<BranchCollector>(*graph, *update);
            if (collector->Bind(objective)) return collector;
            update->branch_note = "A shared Dense output or its ReLU needs a distinct path to each loss.";
        } catch (const std::exception&) {
            Unavailable(*update);
        }
        return {};
    }

    BranchCollector(GraphExecutableModel& model, Step& update) : model_(model), update_(update) {}

    void Observe(int node, int pin, int source, int output, const Tensor* gradient) noexcept {
        if (failed_) return;
        for (size_t i = 0; i < weights_.heads.size(); ++i) {
            auto& head = weights_.heads[i];
            if (head.node != node || head.pin != pin) continue;
            Timer time{update_};
            failed_ = true;
            try {
                // A loss seeds its prediction pin directly. Other edges
                // carry both endpoints in the input-return callback.
                if ((source < 0 ? node != head.loss : head.source != source || head.output != output) ||
                    !head.gradient.empty() || !gradient || !Project(*gradient, head, biases_.heads[i])) {
                    update_.branch_note = "Missing or repeated return, incompatible shape, or branch budget exceeded.";
                    return;
                }
                failed_ = false;
            } catch (const std::exception&) {
                Unavailable(update_);
            }
            return;
        }
    }

    void Finish(const backward_history::Pass& pass) noexcept {
        if (failed_) return;
        Timer time{update_};
        try {
            for (size_t i = 0; i < weights_.heads.size(); ++i) {
                auto& head = weights_.heads[i];
                if (head.gradient.empty() || pass.truncated || pass.accumulation || pass.window != 1) {
                    update_.branch_note = "The complete set of branch returns for this step was unavailable.";
                    return;
                }
                for (const auto& loss : pass.losses) {
                    if (loss.node != head.loss || loss.pin != loss_pins_[i] || !std::isfinite(loss.reduced)) continue;
                    for (Branch* item : {&head, &biases_.heads[i]}) {
                        item->has_reduced = true;
                        item->mean = loss.mean;
                        item->reduced = loss.reduced;
                    }
                    break;
                }
            }
            const std::string prefix = "layer" + std::to_string(weights_.module) + ".";
            update_.branches.emplace(prefix + "weight", std::move(weights_));
            update_.branches.emplace(prefix + "bias", std::move(biases_));
        } catch (const std::exception&) {
            update_.branches.clear();
            Unavailable(update_);
        }
    }

private:
    struct Timer {
        Step& step;
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        ~Timer() {
            step.capture_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
    };

    static void Unavailable(Step& update) noexcept {
        try {
            update.branch_note = "Branch capture failed. Only observed optimizer values are available.";
        } catch (const std::bad_alloc&) {
            update.branch_note.clear();
        }
    }

    // From each Predictions pin follow only unambiguous, single-input
    // paths to the first fan-out. Refuse nested fan-outs and reused nodes.
    const CompiledGraphEdge* Input(int node, int pin = -1) const {
        const CompiledGraphEdge* result = nullptr;
        for (const auto& edge : model_.Plan().edges) {
            if (edge.to_node_id != node || (pin >= 0 && edge.to_pin_id != pin)) continue;
            if (result || !edge.rows_as_steps.empty()) return nullptr;
            result = &edge;
        }
        return result;
    }

    size_t Consumers(int node) const {
        const auto& edges = model_.Plan().edges;
        return static_cast<size_t>(std::count_if(edges.begin(), edges.end(),
            [node](const auto& edge) { return edge.from_node_id == node; }));
    }

    int ModuleIndex(int node) const {
        const auto& ids = model_.LayerNodeIds();
        const auto it = std::find(ids.begin(), ids.end(), node);
        if (it == ids.end() || std::find(it + 1, ids.end(), node) != ids.end()) return -1;
        return static_cast<int>(it - ids.begin());
    }

    bool Bind(const RunObjective& objective) {
        const auto& plan = model_.Plan();
        for (size_t i = 0; i < objective.Count(); ++i) {
            const auto& loss = objective.At(i);
            if (loss.node_id != plan.heads[i].loss_node_id || loss.prediction_pin_id < 0 ||
                loss.prediction_pin_id != plan.heads[i].prediction_pin_id) return false;
            auto* edge = Input(loss.node_id, loss.prediction_pin_id);
            for (size_t depth = 0; edge && Consumers(edge->from_node_id) == 1; ++depth) {
                if (depth >= plan.nodes.size() || ModuleIndex(edge->from_node_id) < 0) return false;
                edge = Input(edge->from_node_id);
            }
            if (!edge || Consumers(edge->from_node_id) != objective.Count()) return false;
            for (const auto& other : weights_.heads) {
                if (other.source != edge->from_node_id || other.output != edge->from_pin_id ||
                    other.loss == loss.node_id || other.node == edge->to_node_id) return false;
            }
            auto& head = weights_.heads.emplace_back();
            head.source = edge->from_node_id;
            head.output = edge->from_pin_id;
            head.node = edge->to_node_id;
            head.pin = edge->to_pin_id;
            head.loss = loss.node_id;
            head.label = loss.label.empty() || loss.label.size() > 256 ?
                "Loss #" + std::to_string(loss.node_id) : loss.label;
            head.weight = loss.weight;
            loss_pins_.push_back(loss.prediction_pin_id);
        }
        int node = weights_.heads.front().source;
        int module = ModuleIndex(node);
        if (module < 0) return false;
        if (dynamic_cast<ReLUModule*>(model_.LayerModule(module))) {
            const auto* edge = Input(node);
            if (!edge || Consumers(edge->from_node_id) != 1) return false;
            gated_ = true;
            node = edge->from_node_id;
            module = ModuleIndex(node);
        }
        if (module < 0 || !dynamic_cast<LinearModule*>(model_.LayerModule(module))) return false;
        weights_.node = node;
        weights_.module = module;
        biases_ = weights_;
        input_ = Input(node);
        return input_ != nullptr;
    }

    static bool Matrix(const Tensor* t) {
        return t && t->GetDataType() == DataType::Float32 && t->Shape().size() == 2 &&
               t->Shape()[0] && t->Shape()[1] && t->Shape()[0] <= 65536 / t->Shape()[1];
    }

    // Same row-major G^T X and sum(G, 0) as LinearLayer::Backward.
    // Reduce the entire batch on the selected backend. Only the requested
    // leading rows/columns participate, never a partial batch.
    bool Project(const Tensor& returned, Branch& weight, Branch& bias) {
        const auto* x = model_.FindCachedTensor(input_->from_node_id, input_->from_pin_id);
        const auto* y = model_.FindCachedTensor(weight.source, weight.output);
        if (!Matrix(x) || !Matrix(y) || !Matrix(&returned) || y->Shape() != returned.Shape() ||
            x->Shape()[0] != y->Shape()[0]) return false;
        const size_t in = x->Shape()[1], out = y->Shape()[1];
        weights_.shape = {out, in};
        biases_.shape = {out};
        const size_t cols = std::min(in, kValues);
        const size_t rows = std::min(out, (kValues + cols - 1) / cols);
        const size_t units = std::min(out, kValues);
        const auto leading = [](const af::array& array, size_t count) -> af::array {
            if (count == static_cast<size_t>(array.dims(1))) return array;
            return array(af::span, af::seq(0, static_cast<int>(count) - 1));
        };
        af::array g = leading(returned.GetArrayRowMajor2D(), units);
        if (gated_) g = g * (leading(y->GetArrayRowMajor2D(), units) > 0.f).as(f32);
        const af::array dw = DeviceMatMulTN(leading(g, rows), leading(x->GetArrayRowMajor2D(), cols));
        const af::array db = af::flat(af::sum(g, 0));
        const size_t count = std::min(kValues, rows * cols);
        const af::array flat = af::flat(af::transpose(dw));
        const auto packed = af::join(0, flat(af::seq(0, static_cast<int>(count) - 1)), db);
        if (static_cast<size_t>(packed.elements()) != count + units) return false;
        std::vector<float> values(count + units);
        ReadDebugValues(packed, values.data(), "StudioExplainUpdate", "per-head Dense weight and bias gradients");
        if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) return false;
        weight.gradient.assign(values.begin(), values.begin() + count);
        bias.gradient.assign(values.begin() + count, values.end());
        return true;
    }

    GraphExecutableModel& model_;
    Step& update_;
    const CompiledGraphEdge* input_ = nullptr;
    std::vector<int> loss_pins_;
    Attribution weights_, biases_;
    bool gated_ = false, failed_ = false;
};
}  // namespace cyxwiz::update_history
