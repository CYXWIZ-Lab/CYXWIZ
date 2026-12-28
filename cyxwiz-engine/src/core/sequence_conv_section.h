#pragma once

#include "audio_features.h"
#include "global_pool_statistics.h"
#include "graph_compiler.h"
#include "spatial_layer_shapes.h"

#include <cyxwiz/sequence_lengths.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

// The 1-D (Conv1D) section of a sequential model (TOFIX140): the layers that
// run on [L,C,N] sequences, from the first Conv1D up to the Flatten or Global
// Avg / Max Pool that turns each sample back into a row for Dense. It opens either
// on the model's input (Conv1D first: the rows of time-series windows and
// tables, the [N,L,C] features of audio) or after an Embedding ([N,L,E] token
// vectors). Inside it run Conv1D, Max / Avg Pool 1D (TOFIX251 251.10b), the
// activations, Dropout and, after the first Conv1D, Batch Norm (251.10d:
// SequenceBatchNormModule, each channel over the rows' real steps). When the batches carry each row's length, every
// Conv1D and 1-D pool reads its row's own steps and the closing global pool
// pools them (sequence_length_readers.h): `windows` gives each layer the
// windows between the section's input and it, so it knows its rows' lengths.
// ModelBuilder builds from it. A graph that branches, and a chain whose 1-D
// layers form no such section (a Conv1D into an LSTM, after a Transformer
// Encoder), have none: each of their layers has its own path
// (sequence_paths.h, RunsOnSequencePaths).
struct SequenceConvSection {
  static constexpr size_t kNone = std::numeric_limits<size_t>::max();
  size_t open_index = kNone;                  // the first Conv1D
  bool from_rows = false;                     // opens on the input rows, else on [N,L,C] sequences
  size_t close_index = kNone;                 // the Flatten / global pool that ends it
  bool global_pool = false;                   // it is a Global Avg / Max Pool ([N,C] rows)
  std::vector<size_t> close_sample;           // [L,C] entering the close
  size_t features = 0;                        // row width after it: C*L, or C (2C for mean + std)
  // The [L,C] sample entering each section layer (index = layer index);
  // empty when the input length is not known yet (audio that is not loaded).
  std::vector<std::vector<size_t>> input_shapes;
  // The 1-D windows (Conv1D, the pools) between the section's input and
  // each section layer and the close (index = layer index), in order.
  std::vector<std::vector<SequenceWindow>> windows;
};

// The window a Conv1D or 1-D pool slides along the steps. Throws
// std::invalid_argument for a setting the shape rule refuses.
inline SequenceWindow SequenceWindowOf(const CompiledLayer &layer) {
  const spatial::Geometry g = spatial::ResolveGeometry(layer.type, layer.parameters, 0);
  return {static_cast<size_t>(g.kernel), static_cast<size_t>(g.stride), static_cast<size_t>(g.padding),
          static_cast<size_t>(g.dilation)};
}

// The [L,C] sample of the model's input for a Conv1D that reads it. Audio
// features are [N,L,C] batches, a frame after another. Rows are channel-major,
// torch's [N,C,L]: time-series windows say so in `sequence_input_shape`; plain
// table rows are one channel.
inline std::vector<size_t> SequenceInputSample(const TrainingConfiguration &config) {
  if (ReadsFrameSequences(config)) return config.input_shape;
  if (!config.sequence_input_shape.empty()) return config.sequence_input_shape;
  if (config.input_shape.size() == 1 && config.preprocessing_domain != PreprocessingDomain::Audio)
    return {config.input_shape[0], 1};
  return {};
}

// Layer `index` is a Batch Norm strictly inside the Conv1D section: after its
// first Conv1D, before the Flatten or global pool that ends it.
inline bool IsSequenceSectionBatchNorm(const SequenceConvSection &section, size_t index) {
  return index > section.open_index && index < section.close_index && index < section.input_shapes.size();
}

// nullopt when the model has no Conv1D, for a graph that branches, and for a
// chain whose 1-D layers do not all run in one section.
inline std::optional<SequenceConvSection>
ResolveSequenceConvSection(const TrainingConfiguration &config) {
  if (config.RunsOnGraphRuntime()) return std::nullopt;
  const auto &layers = config.layers;
  size_t open = SequenceConvSection::kNone;
  for (size_t i = 0; i < layers.size(); ++i) {
    if (layers[i].type == gui::NodeType::Conv1D) {
      open = i;
      break;
    }
  }
  if (open == SequenceConvSection::kNone) return std::nullopt;
  for (size_t i = 0; i < open; ++i)
    if (spatial::IsSequenceWindowLayer(layers[i].type)) return std::nullopt;

  SequenceConvSection section;
  section.open_index = open;
  std::vector<size_t> shape;
  if (open == 0) {
    section.from_rows = !ReadsFrameSequences(config);
    shape = SequenceInputSample(config);
  } else {
    size_t before = open;
    while (before > 0 && spatial::IsShapePreservingLayer(layers[before - 1].type)) --before;
    if (before == 0 || layers[before - 1].type != gui::NodeType::Embedding) return std::nullopt;
    if (layers[before - 1].output_shape.size() == 2) shape = layers[before - 1].output_shape;
  }

  bool closed = false;
  std::vector<SequenceWindow> windows;  // those before layer i
  for (size_t i = open; i < layers.size(); ++i) {
    const auto &layer = layers[i];
    if (closed) {
      if (spatial::IsSequenceWindowLayer(layer.type)) return std::nullopt;
      continue;
    }
    section.windows.resize(i + 1);
    section.windows[i] = windows;
    if (layer.type == gui::NodeType::Flatten || spatial::IsGlobalPoolLayer(layer.type)) {
      section.close_index = i;
      section.global_pool = spatial::IsGlobalPoolLayer(layer.type);
      section.close_sample = shape;
      if (shape.size() == 2)
        section.features = !section.global_pool                       ? shape[0] * shape[1]
                           : GivesMeanAndStd(layer.type, layer.parameters) ? 2 * shape[1]
                                                                           : shape[1];
      closed = true;
      continue;
    }
    if (layer.type == gui::NodeType::Output) continue;
    section.input_shapes.resize(i + 1);
    section.input_shapes[i] = shape;
    if (spatial::IsShapePreservingLayer(layer.type) || layer.type == gui::NodeType::BatchNorm) continue;
    if (!spatial::IsSequenceWindowLayer(layer.type)) return std::nullopt;
    try {
      if (shape.empty())
        spatial::ResolveGeometry(layer.type, layer.parameters, 0);
      else
        shape = spatial::SequenceSampleShapeAfter(layer.type, layer.parameters, shape);
      windows.push_back(SequenceWindowOf(layer));
    } catch (const std::invalid_argument &) {
      return std::nullopt;  // Compile reports the setting on its node
    }
  }
  if (!closed) return std::nullopt;
  return section;
}

inline bool HasSequenceWindowLayer(const TrainingConfiguration &config) {
  return std::any_of(config.layers.begin(), config.layers.end(),
                     [](const CompiledLayer &layer) { return spatial::IsSequenceWindowLayer(layer.type); });
}

// The model runs its 1-D layers (Conv1D, Max / Avg Pool 1D, the Batch Norm,
// Flatten and global pools on their steps) batch-first, [N, L, C], each with
// the windows of its own path (sequence_paths.h): every graph that branches,
// and a chain with 1-D layers that form no section.
inline bool RunsOnSequencePaths(const TrainingConfiguration &config) {
  return config.RunsOnGraphRuntime() || (HasSequenceWindowLayer(config) && !ResolveSequenceConvSection(config));
}

// The [L, C] steps a chain's first layer reads the data's rows as, through the
// Reshape and Permute the model builder puts before it: LSTM / GRU / RNN on a
// Time Series Window's rows, and a Conv1D or 1-D pool that runs on sequence
// paths. Empty for any other chain (a Conv1D section turns its rows itself),
// and for a graph that branches (CompiledGraphEdge::rows_as_steps).
inline std::vector<size_t> ChainRowsAsSteps(const TrainingConfiguration &config) {
  if (config.RunsOnGraphRuntime() || config.layers.empty() || ReadsFrameSequences(config)) return {};
  const gui::NodeType first = config.layers.front().type;
  std::vector<size_t> steps;
  if (first == gui::NodeType::LSTM || first == gui::NodeType::GRU || first == gui::NodeType::RNN)
    steps = config.sequence_input_shape;
  else if (spatial::IsSequenceWindowLayer(first) && RunsOnSequencePaths(config))
    steps = SequenceInputSample(config);
  if (steps.size() != 2 || steps[0] * steps[1] != config.input_size) return {};
  return steps;
}

} // namespace cyxwiz
