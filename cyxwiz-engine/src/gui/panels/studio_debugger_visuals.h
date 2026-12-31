#pragma once

#include "../../core/backward_history.h"
#include "../../core/layer_capture_store.h"
#include "../../core/studio_visuals_presentation.h"

namespace cyxwiz::studio_visuals {
struct PairRead {
    int first = 0, last = 0;
    int loss = -1;
    std::string run;
    bool ready = false;
    Comparison result;
    Frame early, late;
    const Frame& At(int epoch) const { return epoch == first ? early : late; }
};
struct HistoryRead {
    int epoch = 0;
    bool ready = false;
    std::optional<backward_history::Pass> peer;
};
struct Selection {
    size_t index = 0;
    int epoch = 0;
    backward_history::Event key;
    bool fallback = false;
};
struct State {
    int mode = 0, scale = 0;
    size_t item = 0, slot = 0, element = 0;
    Selection gradient, event;
    int prediction_peer = 0;
    std::vector<Head> heads;
    size_t selected = 0;
    int filter = 0, seek = 0;
    std::string bound_run;
    std::shared_ptr<PairRead> predictions, sibling;
    const Head* Selected() const { return heads.size() > 1 ? &heads[selected] : nullptr; }
    std::shared_ptr<HistoryRead> history;
    int path_epoch = 0;
    Path path;
    size_t revealed = SIZE_MAX;
    bool fit = false;
    float viewport_width = 0;
};
enum class Jump { None, Fixed, Gradient, Event, Epoch };
void Bind(State&, const TrainingRunRecord&, const StudioRecording&);
const Frame* FixedFrame(State&, const TrainingRunRecord&, const StudioRecording&, int epoch, bool select);
Jump Draw(State& state, const TrainingRunRecord& run, int epoch,
          const std::vector<LayerCaptureInfo>& captures, const StudioRecording& graph,
          const backward_history::Pass* pass, bool loading, bool inspector, bool beside);
} // namespace cyxwiz::studio_visuals
