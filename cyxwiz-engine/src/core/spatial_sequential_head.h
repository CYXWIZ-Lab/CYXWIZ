#pragma once

#include "graph_compiler.h"
#include "sequence_pool_layers.h"
#include "spatial_layer_shapes.h"

#include <optional>
#include <vector>

namespace cyxwiz {

// Which layers run on pictures, [H,W,C,N] tensors (TOFIX140 A1): from the first
// layer over height and width up to the Flatten or global pool (Global Avg / Max
// Pool) that makes rows of them again. A model with one input has one such
// section, from its start; one whose inputs are the pins of a Data Loader has
// one on each pin that reaches such a layer (MarkPictureNodes). A model may also
// stay on pictures to its end (it outputs [H,W,C,N]).
struct SpatialSequentialHead {
  struct Layer {
    std::vector<size_t> sample;  // the [H,W,C] entering it; empty: not known
    bool inside = false;         // it runs on pictures
    bool ends = false;           // the Flatten / global pool after them
    size_t features = 0;         // the row's width after that: H*W*C, or C
  };
  std::vector<Layer> layers;  // one a layer of the model

  bool Inside(size_t i) const { return i < layers.size() && layers[i].inside; }
  bool Ends(size_t i) const { return i < layers.size() && layers[i].ends; }
};

// A model whose one input is a picture takes its rows as [H,W,C,N]
// (TrainingExecutor / TestExecutor wrap the batch with SpatialBatchFromRows):
// its first layer is one over height and width. A global pool first pools an
// image's [H,W,C], or audio features over their frames
// (sequence_pool_layers.h: they stay [N, frames, bins]).
inline bool UsesSpatialSequentialInput(const TrainingConfiguration &config) {
  return !config.layers.empty() && !config.HasFields() &&
         (spatial::IsSpatialLayer(config.layers.front().type, config.layers.front().input_shape) ||
          (spatial::IsGlobalPoolLayer(config.layers.front().type) && !PoolsSequenceSteps(config, 0)));
}

// Marks the plan's nodes that run on pictures, and the edges that give one the
// rows of a part of the batch. Run when every layer has its input shape.
void MarkPictureNodes(TrainingConfiguration &config);

// Resolves the layers' places. Only an explicit spatial layer opts in; ordinary
// tabular/sequence paths are untouched. Throws std::invalid_argument with the
// layer index when a layer cannot run where it stands.
std::optional<SpatialSequentialHead> ResolveSpatialSequentialHead(const TrainingConfiguration &config);

} // namespace cyxwiz
