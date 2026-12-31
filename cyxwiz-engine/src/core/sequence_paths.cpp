#include "sequence_paths.h"

#include "noise_removal.h"
#include "paired_speech_text.h"
#include "sequence_pool_layers.h"

#include <cyxwiz/window_geometry.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

SequenceLengthRule SequenceLengthRule::After(const SequenceWindow& window) const {
    const auto offset = window_geometry::Offset(window.kernel, window.stride, window.padding, window.dilation);
    const auto step = static_cast<int64_t>(window.stride);
    constexpr auto high = (std::numeric_limits<int64_t>::max)();
    constexpr auto low = (std::numeric_limits<int64_t>::min)();
    const auto scale = [&](int64_t value) {
        if (stride <= 0 || value > high / stride || value < low / stride)
            throw std::invalid_argument("sequence window product exceeds int64");
        return value * stride;
    };
    const auto delta = scale(offset + step);
    const auto needs = scale(std::max<int64_t>(1, -offset));
    if ((delta > 0 && add > high - delta) || (delta < 0 && add < low - delta) ||
        (add < 0 && needs > high + add))
        throw std::invalid_argument("sequence window offset exceeds int64");
    const auto next = add + delta;
    if (next > high - static_cast<int64_t>(window_geometry::index_limit))
        throw std::invalid_argument("sequence window has no room for int32 row lengths");
    return {next, scale(step), std::max(shortest, needs - add)};
}

size_t SequenceLengthRule::StepsOf(size_t length) const {
    if (length > window_geometry::index_limit || stride <= 0 ||
        add > (std::numeric_limits<int64_t>::max)() - static_cast<int64_t>(length))
        throw std::invalid_argument("sequence row is outside the supported length range");
    const auto steps = static_cast<int64_t>(length);
    return steps < shortest ? 0 : static_cast<size_t>((steps + add) / stride);
}

std::vector<SequenceWindow> SequencePath::LengthWindows() const {
    std::vector<SequenceWindow> list;
    list.reserve(windows.size());
    for (const SequencePathWindow& w : windows) list.push_back(w.window);
    return list;
}

const std::vector<size_t>* CompiledEdgeShape(const TrainingConfiguration& config, const CompiledGraphEdge& edge) {
    for (const CompiledLayer& layer : config.layers)
        if (layer.node_id == edge.from_node_id) return &layer.output_shape;
    const auto shapes = config.graph_op_output_shapes.find(edge.from_node_id);
    if (shapes == config.graph_op_output_shapes.end()) return nullptr;
    const auto& nodes = config.graph_plan.nodes;
    const auto from = std::find_if(nodes.begin(), nodes.end(),
                                   [&edge](const CompiledGraphNode& node) { return node.node_id == edge.from_node_id; });
    if (from == nodes.end()) return nullptr;
    const auto& pins = from->output_pin_ids;
    const auto index = static_cast<size_t>(std::find(pins.begin(), pins.end(), edge.from_pin_id) - pins.begin());
    return index < shapes->second.size() ? &shapes->second[index] : nullptr;
}

namespace {

// What layer `index` passes on of the path that reaches it.
SequencePath PathAfterLayer(const TrainingConfiguration& config, size_t index, const SequencePath& in,
                            const CompiledGraphNode& node, SequencePaths& paths) {
    const CompiledLayer& layer = config.layers[index];
    SequencePath out;
    if (spatial::IsSequenceWindowLayer(layer.type)) {
        out = in;
        out.steps = out.conv_steps = true;
        try {
            const SequenceWindow window = SequenceWindowOf(layer);
            out.rule = in.rule.After(window);
            if (!SequenceLengthRule{}.After(window).KeepsEveryLength()) out.windows.push_back({window, index});
        } catch (const std::invalid_argument&) {
            if (!paths.invalid_window) paths.invalid_window = index;
            out.origin.reset();
        }
        return out;
    }
    if (layer.type == gui::NodeType::BatchNorm) return in.steps && HasSequenceWindowLayer(config) ? in : out;
    if (layer.type == gui::NodeType::LengthRegulator) {
        // Its frames start a sequence of their own: in training its frames part's.
        out.steps = true;
        out.origin = node.output_pin_ids.empty() ? node.node_id : node.output_pin_ids.front();
        for (const CompiledFieldPin& field : config.fields)
            if (field.name == layer.frames_part && field.pin_id >= 0) out.origin = field.pin_id;
        if (!layer.output_shape.empty()) out.longest = layer.output_shape.front();
        return out;
    }
    if (layer.type == gui::NodeType::DurationAverage || layer.type == gui::NodeType::ApplyMask) {
        // One value a character: the text's own steps again. Or one a sample
        // (TOFIX251 251.21d): the sound's.
        const char* const part = layer.type == gui::NodeType::ApplyMask ? kSoundPart : kSpeechTextField;
        out.steps = true;
        out.origin = node.output_pin_ids.empty() ? node.node_id : node.output_pin_ids.front();
        for (const CompiledFieldPin& field : config.fields)
            if (field.name == part && field.pin_id >= 0) out.origin = field.pin_id;
        if (!layer.output_shape.empty()) out.longest = layer.output_shape.front();
        return out;
    }
    const SequenceStepRule rule = SequenceStepRuleOf(layer.type, layer.parameters);
    if (rule.starts || rule.keeps) {
        // A part with one vector per row (an Embedding of the speaker's id) has no steps.
        if (rule.starts && config.HasFields() && layer.output_shape.size() == 1) return out;
        out = in;
        out.steps = rule.starts || in.steps;
        out.conv_steps = in.conv_steps &&
                         (spatial::IsShapePreservingLayer(layer.type) || layer.type == gui::NodeType::PReLU ||
                          layer.type == gui::NodeType::SqueezeExcitation);
        return out;
    }
    // [T, 1] -> [T]: one value a step, on the same axis (a durations head).
    if (layer.type == gui::NodeType::Squeeze && layer.input_shape.size() == 2 && layer.output_shape.size() == 1 &&
        layer.output_shape.front() == layer.input_shape.front()) {
        out = in;
        out.steps = out.conv_steps = false;
    }
    return out;
}

// A row length at which the two rules differ: the longest one up to
// `longest`, else the first above it; 0 when they differ too far out to name.
size_t LengthWhereTheyDiffer(const SequenceLengthRule& a, const SequenceLengthRule& b, size_t longest) {
    // Each rule is constant until its next step change. After the
    // first change these boundaries are exactly one stride apart. If
    // two consecutive changes coincide, the strides coincide too.
    constexpr auto limit = static_cast<int64_t>(window_geometry::index_limit);
    const auto start = static_cast<int64_t>(std::min(longest, window_geometry::index_limit));
    if (a.stride == b.stride && a.add == b.add && a.shortest != b.shortest) {
        const auto first = std::min(a.shortest, b.shortest);
        const auto last = std::max(a.shortest, b.shortest) - 1;
        if (first > limit) return 0;
        return static_cast<size_t>(start < first ? first : std::min(start, last));
    }
    for (const bool forward : {false, true}) {
        auto row = start;
        // Check the starting row, the first nonempty row and up to
        // two further transitions (the first interval may be partial).
        for (int i = 0; i < 4; ++i) {
            if (a.StepsOf(row) != b.StepsOf(row)) return static_cast<size_t>(row);
            const auto distance = [&](const SequenceLengthRule& rule) -> int64_t {
                if (row < rule.shortest) return forward ? rule.shortest - row : row + 1;
                const auto remainder = (row + rule.add) % rule.stride;
                return forward ? rule.stride - remainder : std::min(remainder, row - rule.shortest) + 1;
            };
            const auto jump = std::min(distance(a), distance(b));
            if (jump > (forward ? limit - row : row)) break;
            row += forward ? jump : -jump;
        }
    }
    return 0;
}

}  // namespace

SequencePaths ResolveSequencePaths(const TrainingConfiguration& config) {
    SequencePaths paths;
    paths.inputs.resize(config.layers.size());
    const CompiledGraphPlan& plan = config.graph_plan;
    const bool chain = !config.RunsOnGraphRuntime();
    if (chain ? !RunsOnSequencePaths(config) : !plan.available) return paths;

    // Where the sequence of the model's one input begins.
    SequencePath start;
    if (!config.HasFields()) {
        start.steps = InputIsSequenceSteps(config);
        if (config.input_shape.size() <= 2) start.origin = SequencePath::kModelInput;
    }
    const auto enter_layer = [&](size_t index, SequencePath in, const CompiledGraphNode& node) {
        const auto& shape = config.layers[index].input_shape;
        if (in.origin && in.rule.KeepsEveryLength() && !shape.empty()) in.longest = shape.front();
        SequencePath out = PathAfterLayer(config, index, in, node, paths);
        paths.outputs[config.layers[index].node_id] = out;
        paths.inputs[index] = std::move(in);
        return out;
    };
    if (chain) {
        SequencePath reaching = start;
        reaching.steps = reaching.steps || !ChainRowsAsSteps(config).empty();
        for (size_t i = 0; i < config.layers.size(); ++i) reaching = enter_layer(i, std::move(reaching), {});
        return paths;
    }

    std::map<int, size_t> layer_at;
    for (size_t i = 0; i < config.layers.size(); ++i) layer_at[config.layers[i].node_id] = i;
    std::map<int, std::vector<const CompiledGraphEdge*>> edges_into;
    for (const CompiledGraphEdge& edge : plan.edges) edges_into[edge.to_node_id].push_back(&edge);

    // A source with named parts: a sequence begins at each of its pins.
    std::map<int, SequencePath> parts;
    for (const CompiledFieldPin& field : config.fields) {
        if (field.role != FieldRole::Input || field.pin_id < 0) continue;
        SequencePath& part = parts[field.pin_id];
        part.steps = (field.name == kSpeechAudioField && InputIsSequenceSteps(config)) || field.name == kSoundPart ||
                     (!field.type.empty() && field.lengths_padded && field.sample_shape.size() == 2);
        part.origin = field.pin_id;
    }
    const auto along = [&](const CompiledGraphEdge& edge) -> SequencePath {
        if (!edge.rows_as_steps.empty()) {  // the data's rows, turned into steps on this edge
            SequencePath rows;
            rows.steps = true;
            rows.origin = SequencePath::kModelInput;
            return rows;
        }
        if (const auto part = parts.find(edge.from_pin_id); part != parts.end()) return part->second;
        const auto from = paths.outputs.find(edge.from_node_id);
        return from == paths.outputs.end() ? SequencePath{} : from->second;
    };

    for (const CompiledGraphNode& node : plan.nodes) {
        std::vector<const CompiledGraphEdge*>& incoming = edges_into[node.node_id];
        const auto pin_order = [&node](const CompiledGraphEdge* edge) {
            return std::find(node.input_pin_ids.begin(), node.input_pin_ids.end(), edge->to_pin_id) -
                   node.input_pin_ids.begin();
        };
        std::stable_sort(incoming.begin(), incoming.end(),
                         [&](const auto* a, const auto* b) { return pin_order(a) < pin_order(b); });

        if (const auto layer = layer_at.find(node.node_id); layer != layer_at.end()) {
            enter_layer(layer->second, incoming.empty() ? SequencePath{} : along(*incoming.front()), node);
            continue;
        }
        const bool graph_op = std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(),
                                        node.node_id) != config.graph_op_node_ids.end();
        if (!graph_op) {  // the data, or a step that hands it on
            paths.outputs[node.node_id] = incoming.empty() ? start : along(*incoming.front());
            continue;
        }

        struct Fed {
            const CompiledGraphEdge* edge;
            const std::vector<size_t>* shape;
            SequencePath path;
        };
        std::vector<Fed> fed;
        size_t most = 0;
        for (const CompiledGraphEdge* edge : incoming) {
            fed.push_back({edge, CompiledEdgeShape(config, *edge), along(*edge)});
            if (fed.back().shape && !fed.back().shape->empty()) most = std::max(most, fed.back().shape->front());
        }
        // One step broadcast over the others' (a speaker's [1, D] added to
        // every token) has no part in their lengths.
        if (IsBroadcastingMerge(node.type) && most > 1)
            std::erase_if(fed, [](const Fed& f) { return f.shape && !f.shape->empty() && f.shape->front() == 1; });
        SequencePath out;
        if (sequence_pool_detail::GraphOperationKeepsSequenceAxis(node)) {
            for (size_t i = 0; i < fed.size(); ++i) {
                out.steps = out.steps || fed[i].path.steps;
                out.conv_steps = out.conv_steps || fed[i].path.conv_steps;
                // The last axis of a row of values is the row itself.
                const bool along_row = !IsBroadcastingMerge(node.type) && fed[i].shape && fed[i].shape->size() == 1;
                if (!fed[i].path.origin || along_row) continue;
                if (!out.origin) {
                    out.origin = fed[i].path.origin;
                    out.longest = fed[i].path.longest;
                    out.rule = fed[i].path.rule;
                    out.windows = fed[i].path.windows;
                }
                const auto same = std::find_if(fed.begin(), fed.begin() + static_cast<std::ptrdiff_t>(i),
                                               [&](const Fed& f) { return f.path.origin == fed[i].path.origin; });
                if (same == fed.begin() + static_cast<std::ptrdiff_t>(i) || same->path.rule == fed[i].path.rule) continue;
                SequenceMergeDifference difference{node.node_id, same->path, fed[i].path, same->edge->from_node_id,
                                                   fed[i].edge->from_node_id};
                difference.length = LengthWhereTheyDiffer(same->path.rule, fed[i].path.rule,
                                                          std::max(same->path.longest, fed[i].path.longest));
                paths.differences.push_back(std::move(difference));
            }
        }
        paths.outputs[node.node_id] = std::move(out);
    }
    return paths;
}

std::string SequenceMergeRefusal(const TrainingConfiguration& config, const SequenceMergeDifference& difference) {
    const auto node_named = [&config](int node_id) {
        const auto& nodes = config.graph_plan.nodes;
        const auto node = std::find_if(nodes.begin(), nodes.end(),
                                       [node_id](const CompiledGraphNode& n) { return n.node_id == node_id; });
        return node == nodes.end() ? CompiledGraphNode{} : *node;
    };
    // The last layer that changed the steps, else the node that feeds the merge.
    const auto kept_by = [&](const SequencePath& path, int node_id) {
        return "'" + (path.windows.empty() ? node_named(node_id).name : config.layers[path.windows.back().layer].name) +
               "' keeps ";
    };
    const CompiledGraphNode merge = node_named(difference.merge_node);
    const char* const does = merge.type == gui::NodeType::Multiply      ? "multiplies"
                             : merge.type == gui::NodeType::Average     ? "averages"
                             : merge.type == gui::NodeType::Concatenate ? "joins"
                                                                        : "adds";
    const std::string first = kept_by(difference.first, difference.first_node);
    const std::string second = kept_by(difference.second, difference.second_node);
    const std::string counts =
        difference.length == 0
            ? first + "other steps of a row than " + second.substr(0, second.size() - std::string(" keeps ").size())
            : first + std::to_string(difference.first.rule.StepsOf(difference.length)) + " of " +
                  std::to_string(difference.length) + " steps and " + second +
                  std::to_string(difference.second.rule.StepsOf(difference.length));
    return "'" + merge.name + "' " + does + " sequences whose steps differ: " + counts +
           ". Give both paths the same kernel, stride, padding and dilation, or end each with a global pool first";
}

}  // namespace cyxwiz
