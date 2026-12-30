#pragma once

#include "graph_executable_model.h"
#include "studio_live_debug.h"

namespace cyxwiz {

// Stack-scoped on the training worker. The recording remains attached underneath
// this observer so stepping cannot suppress saved backward events.
class LivePinScope final : public BackwardObserver {
public:
    LivePinScope(IExecutableModel& model, StudioLiveDebug& live, int epoch, int batch)
        : model_(model), live_(live), epoch_(epoch), batch_(batch) {
        if (live_.Watching(false)) {
            graph_ = dynamic_cast<GraphExecutableModel*>(&model_);
            if (graph_) {
                forward_ = [this](const CompiledGraphNode& node, std::optional<size_t> module,
                                  const std::vector<CompiledGraphEdge>& edges, int pin,
                                  const Tensor* outputs, size_t count) {
                    if (prior_forward_) (*prior_forward_)(node, module, edges, pin, outputs, count);
                    if (!live_.Watching(false)) return;
                    const Tensor* input = nullptr;
                    if (edges.size() == 1 && edges.front().rows_as_steps.empty())
                        input = graph_->FindCachedTensor(edges.front().from_node_id, edges.front().from_pin_id);
                    for (size_t i = 0; i < count; ++i) {
                        const int id = pin < 0 && i < node.output_pin_ids.size() ? node.output_pin_ids[i] : pin;
                        Observe([&] { live_.GraphPin(node.node_id, id, false, false, input, outputs+i,
                                                     epoch_, batch_); });
                    }
                };
                prior_forward_ = graph_->ExchangeCaptureObserver(&forward_);
            }
        }
        if (live_.Watching(true)) {
            prior_ = model_.ExchangeHistory(this);
            reverse_ = true;
        }
    }
    LivePinScope(const LivePinScope&) = delete;
    LivePinScope& operator=(const LivePinScope&) = delete;
    ~LivePinScope() override {
        if (reverse_) model_.ExchangeHistory(prior_);
        if (graph_) graph_->ExchangeCaptureObserver(prior_forward_);
    }
    bool GraphForward() const { return graph_ != nullptr; }

    void Skipped(int node) noexcept override {
        if (prior_) prior_->Skipped(node);
        Observe([&] { live_.Skipped(node, epoch_, batch_); });
    }
    void LossReturn(size_t head, const Tensor& value) noexcept override {
        if (prior_) prior_->LossReturn(head, value);
    }
    void Sequential(size_t module, bool input, const Tensor& value) noexcept override {
        if (prior_) prior_->Sequential(module, input, value);
        Observe([&] { live_.SequentialPin(module, input, value, epoch_, batch_); });
    }
    void Graph(int node, int pin, int slot, bool input, int source, int output, const Tensor* value,
               int axis, const char* note) noexcept override {
        if (prior_) prior_->Graph(node, pin, slot, input, source, output, value, axis, note);
        // RunPlan visits each compiled node once. A graph return refers to
        // that pass's single producer, never to a guessed recurrent step.
        const auto* graph = dynamic_cast<const GraphExecutableModel*>(&model_);
        const bool known = graph && input && source >= 0 && output >= 0 &&
            graph->FindCachedTensor(source, output);
        Observe([&] { live_.GraphPin(node, pin, true, input, nullptr, value, epoch_, batch_, source,
                                     output, note, slot, known ? 1 : 0); });
    }

private:
    template<class F> void Observe(F callback) noexcept {
        try { callback(); }
        catch (...) { live_.Unsupported("Live pin read failed. Training continues."); }
    }
    IExecutableModel& model_;
    StudioLiveDebug& live_;
    int epoch_, batch_;
    bool reverse_ = false;
    BackwardObserver* prior_ = nullptr;
    GraphExecutableModel* graph_ = nullptr;
    GraphExecutableModel::CaptureObserver forward_;
    const GraphExecutableModel::CaptureObserver* prior_forward_ = nullptr;
};

} // namespace cyxwiz
