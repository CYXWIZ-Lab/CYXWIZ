#pragma once

#include "../../core/backward_history.h"
#include "../../core/layer_capture_store.h"
#include "../../core/studio_visuals_presentation.h"

namespace cyxwiz::studio_visuals {
struct PairRead {
    int first = 0, last = 0;
    bool ready = false;
    Comparison result;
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
    std::shared_ptr<PairRead> predictions;
    std::shared_ptr<HistoryRead> history;
    int path_epoch = 0;
    Path path;
    size_t revealed = SIZE_MAX;
    bool fit = false;
    float viewport_width = 0;
};
enum class Jump { None, Fixed, Gradient, Event };
Jump Draw(State& state, const TrainingRunRecord& run, int epoch,
          const std::vector<LayerCaptureInfo>& captures, const StudioRecording& graph,
          const backward_history::Pass* pass, bool loading, bool inspector, bool beside);
} // namespace cyxwiz::studio_visuals
