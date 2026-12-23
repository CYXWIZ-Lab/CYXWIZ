#pragma once

#include "audio_features.h"
#include "global_pool_statistics.h"
#include "graph_compiler.h"
#include "spatial_layer_shapes.h"

#include <cyxwiz/sequence_lengths.h>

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
// The compiler reports its rules; ModelBuilder builds from it. A graph that
// branches has no section: each of its layers has its own path (sequence_paths.h).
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

// Throws std::invalid_argument with the layer index when the section is not
// well formed; nullopt when the model has no Conv1D, and for a graph that
// branches.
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
  const auto outside = [&layers](size_t i) {
    return std::invalid_argument(layers[i].name + " runs on a Conv1D's [L, C] output: put it after a Conv1D, before "
                                 "the Flatten or global pool that ends the sequence section (index " +
                                 std::to_string(i) + ")");
  };
  for (size_t i = 0; i < layers.size() && i < open; ++i)
    if (spatial::IsSequenceWindowLayer(layers[i].type)) throw outside(i);
  if (open == SequenceConvSection::kNone) return std::nullopt;

  SequenceConvSection section;
  section.open_index = open;
  std::vector<size_t> shape;
  if (open == 0) {
    section.from_rows = !ReadsFrameSequences(config);
    shape = SequenceInputSample(config);
  } else {
    size_t before = open;
    while (before > 0 && spatial::IsShapePreservingLayer(layers[before - 1].type)) --before;
    if (before == 0 || layers[before - 1].type != gui::NodeType::Embedding)
      throw std::invalid_argument(
          "Conv1D runs on [L, C] sequences: make it the first model layer (time-series windows, audio "
          "features, table rows) or put it after an Embedding (index " + std::to_string(open) + ")");
    if (layers[before - 1].output_shape.size() == 2) shape = layers[before - 1].output_shape;
  }

  bool closed = false;
  std::vector<SequenceWindow> windows;  // those before layer i
  for (size_t i = open; i < layers.size(); ++i) {
    const auto &layer = layers[i];
    if (closed) {
      if (layer.type == gui::NodeType::Conv1D)
        throw std::invalid_argument("Conv1D cannot follow the Flatten or global pool that ended the "
                                    "sequence section (index " + std::to_string(i) + ")");
      if (spatial::IsSequenceWindowLayer(layer.type)) throw outside(i);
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
    if (!spatial::IsSequenceWindowLayer(layer.type))
      throw std::invalid_argument(
          "The sequence section needs Flatten or a global pool before layer index " + std::to_string(i) +
          "; only Conv1D, Max / Avg Pool 1D, Batch Norm, activations and Dropout run on [L, C] sequences");
    try {
      if (shape.empty())
        spatial::ResolveGeometry(layer.type, layer.parameters, 0);
      else
        shape = spatial::SequenceSampleShapeAfter(layer.type, layer.parameters, shape);
      windows.push_back(SequenceWindowOf(layer));
    } catch (const std::invalid_argument &error) {
      throw std::invalid_argument("invalid " + std::string(layer.type == gui::NodeType::Conv1D ? "Conv1D" : "pool") +
                                  " configuration at index " + std::to_string(i) + ": " + error.what());
    }
  }
  if (!closed)
    throw std::invalid_argument(
        "End the sequence section with Flatten or a global pool before Dense and the loss (index " +
        std::to_string(open) + ")");
  return section;
}

} // namespace cyxwiz
