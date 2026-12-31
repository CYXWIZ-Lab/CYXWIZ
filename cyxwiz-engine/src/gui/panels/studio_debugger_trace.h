#pragma once
#include "../../core/studio_result_trace.h"
#include "../../core/layer_capture_store.h"

namespace cyxwiz::result_trace {
struct State {
    Trace trace;
    Point selected;
    std::vector<Point> history;
    std::vector<Step> steps;
    std::vector<bool> marks;
    std::vector<Observation> faults;
    std::vector<float> page;
    size_t base = 0;
    uint64_t capture = 0;
    bool dirty = true, fit = true, reveal = true, tensor = false;
    std::string error;
    std::optional<float> value;
    void Go(Point next, bool remember = true);
};
struct Context {
    const TrainingRunRecord& run;
    int epoch;
    const StudioRecording& graph;
    const backward_history::Pass* pass;
    const LayerCapture* capture;
    const sample_trace::Prediction* prediction;
    const std::function<StudioRecording()>& current;
    const std::function<void(int)>& focus;
    std::string output_rule{};
};
// Return true only when the user explicitly returns to the original sample.
bool Draw(State&, const Context&, bool inspector, bool beside);
} // namespace cyxwiz::result_trace
