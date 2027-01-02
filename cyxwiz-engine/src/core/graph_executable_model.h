#pragma once

#include "compiled_graph_plan.h"
#include "executable_model.h"

#include <cyxwiz/sequential.h>

#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

/**
 * Pin-aware graph executable.
 *
 * Consumes CompiledGraphPlan and executes selected layer nodes plus explicitly
 * enabled graph ops: fan-in nodes (Add, Concatenate, ...) and the Split fan-out.
 * Tensors are cached and gradients accumulated per output pin. Graph ops stay
 * opt-in via graph_op_node_ids so unsupported multi-input/linalg nodes remain
 * blocked at compile/build time.
 */
class GraphExecutableModel final : public IExecutableModel {
public:
    GraphExecutableModel(std::unique_ptr<SequentialModel> model,
                         CompiledGraphPlan plan,
                         std::vector<int> layer_node_ids);
    GraphExecutableModel(std::unique_ptr<SequentialModel> model,
                         CompiledGraphPlan plan,
                         std::vector<int> layer_node_ids,
                         std::vector<int> graph_op_node_ids);

    static bool CanRunLinearPlan(const CompiledGraphPlan& plan,
                                 const std::vector<int>& layer_node_ids,
                                 std::string* reason = nullptr);

    // One input on the data node's pins; refused for a source with named
    // parts (plan field_pins), whose batch goes through ForwardFields.
    Tensor Forward(const Tensor& input) override;
    // Each part bound as an input (plan field_pins) on its own pin, found in
    // the batch by name; a part the batch lacks is refused by name. A model
    // that reads lengths needs them given first (ForwardStep does).
    Tensor ForwardFields(const Batch& batch) override;
    Tensor Backward(const Tensor& grad_output) override;
    // Every loss's prediction from one forward, one backward for them all
    // (TOFIX251 251.15): a reverse walk that sums each node's consumers.
    size_t HeadCount() const override { return plan_.heads.size(); }
    Tensor Prediction(size_t head) const override;
    // A node's output from the last forward, as the pins keep it (a loss
    // target made inside the model, TOFIX251 251.16a); throws before a
    // forward, or for a pin the forward did not fill.
    Tensor OutputOf(int node_id, int pin_id) const override;
    Tensor BackwardHeads(const std::vector<Tensor>& head_gradients) override;
    void StopAfterNode(std::optional<int> node_id) override;
    void SetTraining(bool training) override;

    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    std::set<std::string> GetStateParameterNames() const override { return model_->GetStateParameterNames(); }
    std::map<std::string, Tensor> GetTrainableParameters() override { return model_->GetTrainableParameters(); }
    std::set<std::string> GetFrozenParameterNames() const override { return model_->GetFrozenParameterNames(); }
    std::set<std::string> GetNoDecayParameterNames() const override { return model_->GetNoDecayParameterNames(); }
    void UpdateParameters(Optimizer* optimizer) override;
    std::vector<ModelStateEntry> GetState() override;
    size_t LayerCount() const override { return layer_node_ids_.size(); }
    Module* LayerModule(size_t module_index) override { return model_->GetModule(module_index); }

    // From now on a forward runs `part` alone: some of the plan's nodes in the
    // same order, with the same modules and weights (a speech model's Speak
    // part, speak_plan.h). A backward or a layer outside it is not run.
    // Throws std::invalid_argument for a node the plan does not have.
    void RunOnlyPart(CompiledGraphPlan part);
    const CompiledGraphPlan& Plan() const { return plan_; }
    const std::vector<int>& LayerNodeIds() const { return layer_node_ids_; }
    const std::vector<int>& GraphOpNodeIds() const { return graph_op_node_ids_; }
    const Tensor* FindCachedTensor(int node_id, int pin_id) const;

    // Scoped to a debug forward. The module observer above the graph executor
    // must never receive a made-up module id for a merge or split.
    using CaptureObserver = std::function<void(const CompiledGraphNode&, std::optional<size_t>,
                                               const std::vector<CompiledGraphEdge>&, int,
                                               const Tensor*, size_t)>;
    const CaptureObserver* ExchangeCaptureObserver(const CaptureObserver* observer) {
        return std::exchange(capture_observer_, observer);
    }

private:
    // The forward over the plan, once the input pins hold their tensors.
    Tensor RunPlan();
    bool IsLayerNode(int node_id, size_t* module_index = nullptr) const;
    bool IsGraphOpNode(int node_id) const;
    // One forward's tensors by the pin they leave. A pin holds a tensor it
    // shares with every other pin the same tensor leaves by (the batch on
    // the data node's pins and on the data steps that hand it on): a batch
    // whose values are in host memory is copied once per forward, and goes
    // to the device once for all its readers.
    using CachedTensor = std::shared_ptr<const Tensor>;
    CachedTensor FindSharedTensor(int node_id, int pin_id) const;
    void CacheTensor(int node_id, int pin_id, const Tensor& tensor);
    void ShareTensor(int node_id, int pin_id, CachedTensor tensor);
    // What `edge` gives its node: its pin's tensor, or the data's rows as steps
    // or as pictures (CompiledGraphEdge::rows_as_steps, rows_as_picture), turned
    // once per forward for every node that reads them. Throws when the pin holds
    // nothing.
    const Tensor& InputOver(const CompiledGraphEdge& edge);
    void ObserveLayer(size_t module_index, const Tensor& input, const Tensor& output,
                      std::chrono::steady_clock::time_point start) const;

public:
    // One entry per plan node in execution order. Pin routing is independent
    // of the current batch, including during the reverse traversal.
    struct NodeEdges {
        std::vector<CompiledGraphEdge> incoming;
        int output_pin = -1;
    };
    static std::vector<NodeEdges> BuildNodeEdges(const CompiledGraphPlan& plan);
private:
    // node_edges_ of plan_, a layer with several inputs' one per pin.
    void IndexNodeEdges();

    std::unique_ptr<SequentialModel> model_;
    CompiledGraphPlan plan_;
    std::vector<NodeEdges> node_edges_;
    std::vector<int> layer_node_ids_;
    std::vector<int> graph_op_node_ids_;
    std::map<std::pair<int, int>, CachedTensor> tensor_cache_;
    std::optional<int> stop_after_;  // the node a forward stops after
    std::set<int> stop_nodes_;       // and the nodes it needs, itself included
    CachedTensor data_steps_;  // this forward's rows as steps, once an edge asked for them
    std::vector<size_t> data_rows_shape_;  // the shape of the rows they were turned from
    std::map<std::pair<int, int>, CachedTensor> pictures_;  // this forward's rows as pictures, by pin
    // The modules the last BackwardHeads ran a backward of. A layer it did
    // not reach (a head with no gradient this step) has no gradient: its
    // entries leave GetGradients, as PyTorch leaves a parameter's grad None,
    // instead of the gradient an earlier backward left in it.
    bool backward_ran_ = false;
    std::set<size_t> backward_reached_;
    const CaptureObserver* capture_observer_ = nullptr;
};

} // namespace cyxwiz
