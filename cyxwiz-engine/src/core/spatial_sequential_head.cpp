#include "spatial_sequential_head.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace cyxwiz {
namespace {

using Layer = SpatialSequentialHead::Layer;

// The Flatten or global pool after pictures of `shape`.
Layer EndOf(const CompiledLayer &layer, size_t i, std::vector<size_t> shape) {
  const bool global_pool = spatial::IsGlobalPoolLayer(layer.type);
  if (global_pool && GivesMeanAndStd(layer.type, layer.parameters))
    throw std::invalid_argument(
        "Global Avg Pool's mean + std statistics pool a sequence over time (audio features, token vectors, "
        "a recurrent or attention layer's steps, a Conv1D's output): on an [H,W,C] feature map choose mean "
        "(index " + std::to_string(i) + ")");
  if (shape.empty())
    throw std::invalid_argument(std::string(global_pool ? "A global pool" : "Spatial Flatten") +
                                " requires explicit input_shape [H,W,C]");
  Layer end;
  end.ends = true;
  end.features = global_pool ? shape[2] : SpatialSampleElements(shape);
  end.sample = std::move(shape);
  return end;
}

// A layer on pictures of `shape`, which becomes what leaves it.
Layer OnPictures(const CompiledLayer &layer, size_t i, std::vector<size_t> &shape) {
  const bool spatial_layer = spatial::IsSpatialLayer(layer.type, layer.input_shape);
  // PReLU's per-feature slopes act on dimension 1, which is W in [H,W,C,N]:
  // only the shared slope is element-wise there.
  const bool shared_prelu = layer.type == gui::NodeType::PReLU &&
                            spatial::ParseIntParam(layer.parameters, "num_parameters", 1) == 1;
  if (layer.type == gui::NodeType::PReLU && !shared_prelu)
    throw std::invalid_argument(
        "PReLU before Flatten needs one shared slope (num_parameters = 1); per-channel "
        "slopes are not supported on [H,W,C] samples (index " + std::to_string(i) + ")");
  // BatchNorm before Flatten is BatchNorm2D (per channel); after it, 1-D.
  if (!spatial_layer && !spatial::IsShapePreservingLayer(layer.type) && !shared_prelu &&
      layer.type != gui::NodeType::BatchNorm && layer.type != gui::NodeType::Output)
    throw std::invalid_argument(
        "Spatial head requires Flatten or a global pool before layer index " + std::to_string(i) +
        "; only convolution, pooling, normalisation, upsampling and "
        "activation layers run before Flatten");
  Layer inside;
  inside.inside = true;
  inside.sample = shape;
  if (!spatial_layer) return inside;
  const bool upsampling = layer.type == gui::NodeType::Upsample || layer.type == gui::NodeType::PixelShuffle;
  try {
    if (!shape.empty()) {
      shape = spatial::SampleShapeAfter(layer.type, layer.parameters, shape);
    } else if (upsampling) {  // no sample shape yet: still validate the persisted parameters
      UpsamplingConfiguration resolved;
      if (auto error = ResolveUpsamplingConfiguration(layer.type, layer.parameters, resolved, layer.scale_factor,
                                                      layer.upsample_mode))
        throw std::invalid_argument(*error);
    } else {
      spatial::ResolveGeometry(layer.type, layer.parameters, 0);
    }
  } catch (const std::invalid_argument &error) {
    throw std::invalid_argument(std::string("invalid ") + (upsampling ? "upsampling" : "layer") +
                                " configuration at index " + std::to_string(i) + ": " + error.what());
  }
  return inside;
}

bool EndsPictures(gui::NodeType type) { return type == gui::NodeType::Flatten || spatial::IsGlobalPoolLayer(type); }

// A merge holds pictures, [H,W,C,N], or rows, [N,...], and not one beside the other.
void RefuseRowsAmongPictures(const TrainingConfiguration &config) {
  const CompiledGraphPlan &plan = config.graph_plan;
  const auto node_of = [&](int id) {
    return std::find_if(plan.nodes.begin(), plan.nodes.end(), [&](const CompiledGraphNode &node) { return node.node_id == id; });
  };
  for (const CompiledGraphEdge &edge : plan.edges) {
    const auto from = node_of(edge.from_node_id), to = node_of(edge.to_node_id);
    if (from == plan.nodes.end() || to == plan.nodes.end() || from->on_pictures || !to->on_pictures) continue;
    const auto layer = std::find_if(config.layers.begin(), config.layers.end(), [&](const CompiledLayer &one) { return one.node_id == from->node_id; });
    const auto &ops = config.graph_op_node_ids;
    if (layer == config.layers.end() && std::find(ops.begin(), ops.end(), from->node_id) == ops.end()) continue;  // the data
    throw std::invalid_argument("'" + from->name + "' gives '" + to->name + "' rows of numbers, and its other inputs are pictures: "
                                "numbers and pictures can be joined only after a Flatten or a global pool has made rows of the pictures" +
                                (layer != config.layers.end() ? " (index " + std::to_string(layer - config.layers.begin()) + ")" : ""));
  }
}

} // namespace

std::optional<SpatialSequentialHead> ResolveSpatialSequentialHead(const TrainingConfiguration &config) {
  RefuseRowsAmongPictures(config);
  SpatialSequentialHead head;
  head.layers.resize(config.layers.size());
  if (config.HasFields()) {
    std::unordered_map<int, const CompiledGraphNode *> nodes;
    for (const CompiledGraphNode &node : config.graph_plan.nodes)
      if (node.on_pictures) nodes.emplace(node.node_id, &node);
    for (size_t i = 0; i < config.layers.size(); ++i) {
      const CompiledLayer &layer = config.layers[i];
      if (!nodes.count(layer.node_id)) {
        if (!spatial::IsSpatialLayer(layer.type, layer.input_shape) && !(spatial::IsGlobalPoolLayer(layer.type) && layer.input_shape.size() == 3)) continue;
        throw std::invalid_argument(
            layer.name + " reads height and width, and no picture reaches it: put it on a pin of pictures, before the "
            "Flatten or global pool that makes a row of them (index " + std::to_string(i) + ")");
      }
      std::vector<size_t> shape = layer.input_shape;
      head.layers[i] = EndsPictures(layer.type) ? EndOf(layer, i, std::move(shape)) : OnPictures(layer, i, shape);
    }
    return nodes.empty() ? std::nullopt : std::optional(std::move(head));
  }
  if (!UsesSpatialSequentialInput(config)) return std::nullopt;

  auto shape = config.input_shape;
  if (!shape.empty() && config.input_size != 0 && config.input_size != SpatialSampleElements(shape))
    throw std::invalid_argument("Spatial input_size must match input_shape [H,W,C]");
  bool closed = false;
  for (size_t i = 0; i < config.layers.size(); ++i) {
    const auto &layer = config.layers[i];
    if (closed) {
      if (spatial::IsSpatialLayer(layer.type, layer.input_shape) || spatial::IsGlobalPoolLayer(layer.type))
        throw std::invalid_argument("Spatial layers cannot follow the row Flatten head (index " + std::to_string(i) + ")");
      continue;
    }
    // The compiler's sample entering this layer, from the graph: in a branched
    // graph (a residual block's shortcut) the previous layer in this list is
    // not this layer's input. The walk below is the fallback when it is absent.
    if (layer.input_shape.size() == 3) shape = layer.input_shape;
    closed = EndsPictures(layer.type);
    head.layers[i] = closed ? EndOf(layer, i, shape) : OnPictures(layer, i, shape);
  }
  return head;
}

void MarkPictureNodes(TrainingConfiguration &config) {
  CompiledGraphPlan &plan = config.graph_plan;
  std::unordered_map<int, const CompiledLayer *> layers;
  for (const CompiledLayer &layer : config.layers) layers.emplace(layer.node_id, &layer);

  // What lies on one side of a Flatten is in one layout: the sources whose
  // tensors meet in a node are of one group, and a group is on pictures when a
  // layer over height and width is among its readers.
  std::vector<size_t> group_of;  // the group a group was joined to
  std::vector<bool> pictures;
  const auto root = [&](size_t group) {
    while (group_of[group] != group) group = group_of[group];
    return group;
  };
  const auto add = [&](bool on_pictures) {
    group_of.push_back(group_of.size());
    pictures.push_back(on_pictures);
    return group_of.size() - 1;
  };
  std::map<std::pair<int, int>, size_t> group_at;  // by the output pin [H,W,C] samples leave by
  std::unordered_map<int, size_t> group_through;   // or by the node they pass through
  std::map<std::pair<int, int>, std::vector<size_t>> rows_at;
  if (config.HasFields()) {
    for (const CompiledFieldPin &pin : plan.field_pins) {
      if (pin.role != FieldRole::Input || pin.sample_shape.size() != 3) continue;
      const std::pair<int, int> at{plan.NodeOf(pin), pin.pin_id};
      group_at.emplace(at, add(false));
      rows_at.emplace(at, pin.sample_shape);
    }
  } else if (UsesSpatialSequentialInput(config)) {
    group_through.emplace(plan.data_node_id, add(true));
  }
  if (group_of.empty()) return;

  std::unordered_map<int, size_t> node_group;
  for (const CompiledGraphNode &node : plan.nodes) {
    if (plan.IsLossNode(node.node_id) || node.node_id == plan.optimizer_node_id || plan.CarriesFields(node.node_id) ||
        node.node_id == plan.data_node_id)
      continue;
    std::optional<size_t> group;
    std::optional<std::vector<size_t>> rows;  // of a data step that hands them on
    for (const CompiledGraphEdge &edge : plan.edges) {
      if (edge.to_node_id != node.node_id) continue;
      const std::pair<int, int> from{edge.from_node_id, edge.from_pin_id};
      std::optional<size_t> fed;
      if (const auto at = group_at.find(from); at != group_at.end()) fed = at->second;
      else if (const auto through = group_through.find(edge.from_node_id); through != group_through.end()) fed = through->second;
      if (!fed) continue;
      if (const auto at = rows_at.find(from); at != rows_at.end()) rows = at->second;
      if (group) {
        const size_t one = root(*group), other = root(*fed);
        group_of[other] = one;
        pictures[one] = pictures[one] || pictures[other];
      }
      group = root(*fed);
    }
    if (!group) continue;
    const auto layer = layers.find(node.node_id);
    const bool op = std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(), node.node_id) != config.graph_op_node_ids.end();
    if (layer == layers.end() && !op) {  // a data step
      group_through.emplace(node.node_id, *group);
      if (rows)
        for (const CompiledGraphEdge &edge : plan.edges)
          if (edge.from_node_id == node.node_id) rows_at.emplace(std::pair{edge.from_node_id, edge.from_pin_id}, *rows);
      continue;
    }
    const gui::NodeType type = node.type;
    // Right on the pin it reads the rows, whoever else reads them as pictures.
    if (rows && (type == gui::NodeType::Reshape || type == gui::NodeType::View)) continue;
    node_group.emplace(node.node_id, *group);
    if (layer != layers.end() && (spatial::IsSpatialLayer(type, layer->second->input_shape) || spatial::IsGlobalPoolLayer(type)))
      pictures[root(*group)] = true;
    const auto out = config.graph_op_output_shapes.find(node.node_id);
    const bool stays = layer != layers.end() ? !EndsPictures(type)
                                             : out == config.graph_op_output_shapes.end() || out->second.empty() || out->second.front().size() == 3;
    if (stays) group_through.emplace(node.node_id, *group);
  }

  const auto on_pictures = [&](int node_id) {
    const auto group = node_group.find(node_id);
    return group != node_group.end() && pictures[root(group->second)];
  };
  for (CompiledGraphNode &node : plan.nodes) node.on_pictures = on_pictures(node.node_id);
  for (CompiledGraphEdge &edge : plan.edges) {
    const auto rows = rows_at.find({edge.from_node_id, edge.from_pin_id});
    edge.rows_as_picture = rows != rows_at.end() && on_pictures(edge.to_node_id) ? rows->second : std::vector<size_t>{};
    edge.picture_as_rows = config.HasFields() && plan.IsLossNode(edge.to_node_id) && on_pictures(edge.from_node_id) &&
                           group_through.count(edge.from_node_id) > 0;
  }
}

} // namespace cyxwiz
