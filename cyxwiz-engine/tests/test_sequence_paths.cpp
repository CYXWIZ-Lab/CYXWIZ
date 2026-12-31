// The path of a sequence along a branched graph's edges (sequence_paths.h):
// the closed form of the length rule against the windows run one by one, each
// branch with its own windows, and which merges join different steps. The
// configurations are written by hand, so nothing here depends on Compile.
#include "../src/core/sequence_paths.h"
#include "../src/core/spatial_layer_shapes.h"
#include "../src/core/paired_speech_text.h"

#include <cyxwiz/sequence_lengths.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using cyxwiz::SequenceLengthRule;
using cyxwiz::SequencePath;
using cyxwiz::SequenceWindow;
using T = gui::NodeType;
using Params = std::map<std::string, std::string>;
using Shape = std::vector<size_t>;

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

void CheckLimits() {
    const auto refuses = [](auto operation) {
        try {
            operation();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    constexpr size_t huge = std::numeric_limits<size_t>::max();
    constexpr size_t limit = std::numeric_limits<int32_t>::max();
    Check(refuses([&] { cyxwiz::SequenceLengthAfterWindow(3, {3, 1, 0, huge}); }),
          "refuse an unrepresentable dilation before computing the span");
    Check(refuses([&] { cyxwiz::SequenceLengthAfterWindow(huge, {1, 1, 1}); }),
          "refuse a length that overflows when padded");
    Check(refuses([&] { SequenceLengthRule{}.After({1, limit}).After({1, limit}).After({1, 3}); }),
          "refuse an overflowing composite stride");
    Check(refuses([&] { SequenceLengthRule{}.StepsOf(huge); }), "refuse an unsigned row outside int64");
    Check(refuses([&] {
        cyxwiz::spatial::SequenceSampleShapeAfter(T::Conv1D, {{"kernel_size", "1"}}, {limit + 2, 1});
    }), "refuse an unsupported sequence length");
    Check(refuses([&] {
        cyxwiz::spatial::SequenceSampleShapeAfter(T::Conv1D, {{"kernel_size", "65537"}, {"dilation", "65536"},
                                                              {"padding", "same"}}, {10, 1});
    }), "refuse same padding beyond the backend integer range");
}

// Every kernel, stride, dilation from 1 to 5 and padding from 0 to 5, rows of
// 0 to 64 steps: one window, then every three in a row. A window's steps
// depend on its stride and on its span less its padding only, so three in a row
// take one window for each such pair.
void CheckClosedForm() {
    constexpr size_t kLongest = 64, kTable = 96;  // three paddings of 5 lengthen a row by 30 at most
    struct Entry {
        SequenceWindow window;
        std::vector<size_t> steps;
    };
    std::map<std::pair<long, size_t>, Entry> kinds;
    size_t wrong = 0;
    for (size_t k = 1; k <= 5; ++k)
        for (size_t s = 1; s <= 5; ++s)
            for (size_t p = 0; p <= 5; ++p)
                for (size_t d = 1; d <= 5; ++d) {
                    const SequenceWindow window{k, s, p, d};
                    const SequenceLengthRule rule = SequenceLengthRule{}.After(window);
                    std::vector<size_t> steps;
                    for (size_t length = 0; length <= kTable; ++length) {
                        steps.push_back(cyxwiz::SequenceLengthAfterWindow(length, window));
                        if (rule.StepsOf(length) != steps.back()) ++wrong;
                    }
                    const long needs = static_cast<long>(d * (k - 1) + 1) - 2 * static_cast<long>(p);
                    const auto [found, added] = kinds.try_emplace({needs, s}, Entry{window, steps});
                    if (!added && found->second.steps != steps) ++wrong;
                }
    Check(wrong == 0, "one window: the closed form gives SequenceLengthAfterWindow's steps (" + std::to_string(wrong) +
                          " wrong)");
    wrong = 0;
    for (const auto& [ka, a] : kinds) {
        const SequenceLengthRule first = SequenceLengthRule{}.After(a.window);
        for (const auto& [kb, b] : kinds) {
            const SequenceLengthRule second = first.After(b.window);
            for (const auto& [kc, c] : kinds) {
                const SequenceLengthRule third = second.After(c.window);
                for (size_t length = 0; length <= kLongest; ++length)
                    if (third.StepsOf(length) != c.steps[b.steps[a.steps[length]]]) ++wrong;
            }
        }
    }
    Check(wrong == 0, "three windows in a row: the same steps as one by one, 0 staying 0 (" + std::to_string(wrong) +
                          " wrong of " + std::to_string(kinds.size() * kinds.size() * kinds.size() * (kLongest + 1)) + ")");
    Check(SequenceLengthRule{}.After({3, 1, 1, 1}).KeepsEveryLength() &&
              SequenceLengthRule{}.After({5, 1, 4, 2}).KeepsEveryLength() &&
              !SequenceLengthRule{}.After({3, 2, 1, 1}).KeepsEveryLength(),
          "padding 'same' at stride 1 keeps every length, a stride of 2 does not");
}

// A graph by hand: every node with its inputs, its sample shapes and pins
// (inputs id * 10 + 1.., output id * 10).
struct Graph {
    cyxwiz::TrainingConfiguration config;
    std::map<std::string, int> ids;

    Graph(Shape input, std::vector<std::string> parts = {}) {
        auto& plan = config.graph_plan;
        plan.available = true;
        plan.data_node_id = 1;
        config.input_shape = std::move(input);
        ids["data"] = 1;
        plan.nodes.push_back({T::DataInput, 1, "data"});
        plan.nodes.back().output_pin_ids = {10};
        plan.data_pin_id = 10;
        for (size_t p = 0; p < parts.size(); ++p) {
            const int pin = 1000 + static_cast<int>(p);
            auto& field = config.fields.emplace_back();
            field.name = parts[p];
            field.pin_id = pin;
            field.role = cyxwiz::FieldRole::Input;
            field.lengths_padded = parts[p] != "speaker";
            ids[parts[p]] = -pin;
        }
        if (!parts.empty()) config.field_node_id = plan.field_node_id = 1;
    }

    void Wire(int node, const std::vector<std::string>& inputs) {
        auto& plan = config.graph_plan;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const int from = ids.at(inputs[i]), pin = node * 10 + 1 + static_cast<int>(i);
            plan.nodes.back().input_pin_ids.push_back(pin);
            plan.edges.push_back({from < 0 ? 1 : from, from < 0 ? -from : from * 10, node, pin});
        }
    }
    int Node(T type, const std::string& name, const Params& params, const std::vector<std::string>& inputs) {
        const int id = static_cast<int>(config.graph_plan.nodes.size()) + 1;
        ids[name] = id;
        config.graph_plan.nodes.push_back({type, id, name, params});
        config.graph_plan.nodes.back().output_pin_ids = {id * 10};
        Wire(id, inputs);
        return id;
    }
    Graph& Layer(T type, const std::string& name, const Params& params, const std::vector<std::string>& inputs, Shape in,
                 Shape out) {
        cyxwiz::CompiledLayer layer;
        layer.type = type;
        layer.name = name;
        layer.parameters = params;
        layer.node_id = Node(type, name, params, inputs);
        layer.input_shape = std::move(in);
        layer.output_shape = std::move(out);
        config.layers.push_back(std::move(layer));
        return *this;
    }
    Graph& Merge(T type, const std::string& name, const Params& params, const std::vector<std::string>& inputs, Shape out) {
        const int id = Node(type, name, params, inputs);
        config.graph_op_node_ids.push_back(id);
        config.graph_op_output_shapes[id] = {std::move(out)};
        return *this;
    }
};

Params Conv(int kernel, const std::string& padding, int stride = 1) {
    return {{"filters", "4"}, {"kernel_size", std::to_string(kernel)}, {"stride", std::to_string(stride)},
            {"padding", padding}};
}

const SequencePath& Into(const cyxwiz::SequencePaths& paths, const Graph& g, std::string_view layer) {
    for (size_t i = 0; i < g.config.layers.size(); ++i)
        if (g.config.layers[i].name == layer) return paths.inputs[i];
    throw std::runtime_error("no layer " + std::string(layer));
}

void CheckBranches() {
    Graph g({9});
    g.Layer(T::Embedding, "Embed", {}, {"data"}, {9}, {9, 6});
    for (const int k : {3, 4, 5}) {
        const std::string n = std::to_string(k);
        const size_t left = 10 - static_cast<size_t>(k);
        g.Layer(T::Conv1D, "Conv " + n, Conv(k, "valid"), {"Embed"}, {9, 6}, {left, 4})
            .Layer(T::ReLU, "ReLU " + n, {}, {"Conv " + n}, {left, 4}, {left, 4})
            .Layer(T::GlobalMaxPool, "Pool " + n, {}, {"ReLU " + n}, {left, 4}, {4});
    }
    g.Merge(T::Concatenate, "Join", {{"dim", "1"}}, {"Pool 3", "Pool 4", "Pool 5"}, {12});
    const auto paths = cyxwiz::ResolveSequencePaths(g.config);
    const auto& embed = Into(paths, g, "Embed");
    Check(!embed.steps && embed.origin && embed.longest == 9, "token ids: a row of 9 of the model's input, not yet steps");
    for (const int k : {3, 4, 5}) {
        const auto& pool = Into(paths, g, "Pool " + std::to_string(k));
        const auto windows = pool.LengthWindows();
        Check(pool.steps && pool.conv_steps && windows.size() == 1 && windows[0].kernel == static_cast<size_t>(k) &&
                  pool.rule.StepsOf(9) == static_cast<size_t>(10 - k) && pool.rule.shortest == k,
              "the pool after the kernel " + std::to_string(k) + " has that window alone");
    }
    Check(paths.differences.empty() && !paths.outputs.at(g.ids.at("Join")).origin,
          "the pooled vectors join as plain features");
}

// Two paths of one input added together.
cyxwiz::SequencePaths Side(size_t steps, const Params& conv, const Params& pool, size_t left, std::string* refusal = nullptr) {
    Graph g({steps, 4});
    g.config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    g.Layer(T::Conv1D, "Conv a", conv, {"data"}, {steps, 4}, {left, 4})
        .Layer(T::MaxPool1D, "Pool b", pool, {"data"}, {steps, 4}, {left, 4})
        .Merge(T::Add, "Sum", {}, {"Conv a", "Pool b"}, {left, 4});
    auto paths = cyxwiz::ResolveSequencePaths(g.config);
    if (refusal && !paths.differences.empty()) *refusal = cyxwiz::SequenceMergeRefusal(g.config, paths.differences.front());
    return paths;
}

void CheckMerges() {
    const Params half = {{"pool_size", "2"}, {"stride", "2"}, {"padding", "0"}};
    std::string refusal;
    Graph delayed({1, 4});
    delayed.config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    delayed.Layer(T::Conv1D, "A", Conv(8, "valid"), {"data"}, {1, 4}, {1, 4})
        .Layer(T::Conv1D, "B", Conv(8, "valid"), {"data"}, {1, 4}, {1, 4})
        .Layer(T::Conv1D, "C", Conv(2, "1", 2), {"B"}, {1, 4}, {1, 4})
        .Merge(T::Add, "Delayed", {}, {"A", "C"}, {1, 4});
    const auto after_empty = cyxwiz::ResolveSequencePaths(delayed.config);
    Check(after_empty.differences.size() == 1 && after_empty.differences.front().length == 10,
          "two empty paths first disagree after matching at lengths 8 and 9");
    const auto far = Side(10, Conv(1, "valid", 2000000000),
                          {{"pool_size", "1"}, {"stride", "1999999999"}}, 1);
    Check(far.differences.size() == 1 && far.differences.front().length == 2000000000,
          "locate the first unequal length beyond a large common interval");
    const auto paths = Side(8, Conv(3, "1", 2), half, 4, &refusal);
    Check(paths.differences.size() == 1 && paths.differences[0].length == 7,
          "4 and 4 steps of 8, 4 and 3 of 7: the merge joins different steps");
    Check(refusal == "'Sum' adds sequences whose steps differ: 'Conv a' keeps 4 of 7 steps and 'Pool b' keeps 3. Give "
                     "both paths the same kernel, stride, padding and dilation, or end each with a global pool first",
          "its refusal names both layers and the steps: " + refusal);
    // kernel 2 without padding at stride 2 is the pool's own window.
    Check(Side(8, Conv(2, "valid", 2), half, 4).differences.empty(), "the same window on both paths: no difference");
    Check(Side(8, Conv(3, "same"), {{"pool_size", "3"}, {"stride", "1"}, {"padding", "same"}}, 8).differences.empty(),
          "two windows that keep every length: no difference");

    // A residual over Cross Attention: the same steps, whatever they are.
    Graph residual({7});
    residual.Layer(T::Embedding, "Embed", {}, {"data"}, {7}, {7, 4})
        .Layer(T::CrossAttention, "Attend", {}, {"Embed", "Embed", "Embed"}, {7, 4}, {7, 4})
        .Merge(T::Add, "Sum", {}, {"Embed", "Attend"}, {7, 4});
    Check(cyxwiz::ResolveSequencePaths(residual.config).differences.empty(), "a residual over Cross Attention: no difference");

    // Concatenate: on the features (dim 2) it keeps the steps, along them (dim 1) it does not.
    for (const char* dim : {"2", "1"}) {
        Graph g({7});
        g.Layer(T::Embedding, "Embed", {}, {"data"}, {7}, {7, 4})
            .Layer(T::Conv1D, "Conv", Conv(3, "same"), {"Embed"}, {7, 4}, {7, 4})
            .Merge(T::Concatenate, "Join", {{"dim", dim}}, {"Embed", "Conv"},
                   dim[0] == '2' ? Shape{7, 8} : Shape{14, 4})
            .Layer(T::GlobalAvgPool, "Pool", {}, {"Join"}, dim[0] == '2' ? Shape{7, 8} : Shape{14, 4}, {8});
        const auto resolved = cyxwiz::ResolveSequencePaths(g.config);
        const auto& pool = Into(resolved, g, "Pool");
        const bool features = dim[0] == '2';
        Check(pool.steps == features && pool.conv_steps == features && pool.origin.has_value() == features,
              std::string("Concatenate dim ") + dim + (features ? " keeps the steps" : " ends the sequence"));
    }
}

void CheckConvSteps() {
    Graph g({8, 4});
    g.config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    const Shape in{8, 4}, half{4, 4};
    g.Layer(T::BatchNorm, "Norm of frames", {}, {"data"}, in, in)
        .Layer(T::Conv1D, "Conv", Conv(3, "1", 2), {"data"}, in, half)
        .Layer(T::BatchNorm, "Norm", {}, {"Conv"}, half, half)
        .Layer(T::ReLU, "ReLU", {}, {"Norm"}, half, half)
        .Layer(T::Conv1D, "Short", Conv(3, "1", 2), {"data"}, in, half)
        .Layer(T::LayerNorm, "Per step", {}, {"Short"}, half, half)
        .Merge(T::Add, "Sum", {}, {"ReLU", "Per step"}, half)
        .Layer(T::Flatten, "Flatten", {}, {"Sum"}, half, {16})
        .Layer(T::Dense, "Out", {}, {"Flatten"}, {16}, {1})
        .Merge(T::Concatenate, "All", {{"dim", "1"}}, {"Out", "Out"}, {2});
    const auto paths = cyxwiz::ResolveSequencePaths(g.config);
    Check(!Into(paths, g, "Norm of frames").conv_steps && Into(paths, g, "Norm of frames").steps,
          "the input's frames are steps, not a Conv1D's");
    Check(Into(paths, g, "Norm").conv_steps && Into(paths, g, "ReLU").conv_steps,
          "a Conv1D's steps stay its steps through Batch Norm");
    Check(!paths.outputs.at(g.ids.at("Per step")).conv_steps && paths.outputs.at(g.ids.at("Per step")).steps,
          "Layer Norm gives plain steps");
    const auto& flatten = Into(paths, g, "Flatten");
    Check(paths.differences.empty() && flatten.conv_steps && flatten.windows.size() == 1 &&
              flatten.rule == SequenceLengthRule{}.After({3, 2, 1, 1}) && flatten.longest == 8,
          "a merge is a Conv1D's when any input is, with the windows of either");
    Check(!Into(paths, g, "Out").origin && !Into(paths, g, "Out").steps, "Flatten ends the sequence");
}

void CheckParts() {
    Graph g({12, 3}, {cyxwiz::kSpeechTextField, "speaker", cyxwiz::kSpeechAudioField});
    g.config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    const Shape text{5, 4}, frames{12, 4};
    g.Layer(T::Embedding, "Text", {}, {cyxwiz::kSpeechTextField}, {5}, text)
        .Layer(T::Embedding, "Voice", {}, {"speaker"}, {}, {4})
        .Layer(T::Unsqueeze, "One step", {}, {"Voice"}, {4}, {1, 4})
        .Layer(T::Conv1D, "Conv", Conv(3, "valid"), {"Text"}, text, {3, 4})
        .Merge(T::Add, "Sum", {}, {"One step", "Conv"}, {3, 4})
        .Layer(T::TimeDistributed, "Head", {}, {"Sum"}, {3, 4}, {3, 1})
        .Layer(T::Squeeze, "Values", {}, {"Head"}, {3, 1}, {3})
        .Layer(T::LengthRegulator, "Regulator", {}, {"Text", "Text"}, text, frames)
        .Layer(T::Conv1D, "Frames", Conv(3, "same"), {"Regulator"}, frames, frames)
        .Merge(T::Add, "With audio", {}, {"Frames", cyxwiz::kSpeechAudioField}, frames);
    for (auto& layer : g.config.layers)
        if (layer.name == "Regulator") layer.frames_part = cyxwiz::kSpeechAudioField;
    const auto paths = cyxwiz::ResolveSequencePaths(g.config);
    const int text_pin = g.config.fields[0].pin_id, audio_pin = g.config.fields[2].pin_id;
    const auto& sum = paths.outputs.at(g.ids.at("Sum"));
    Check(sum.origin == text_pin && sum.rule.StepsOf(5) == 3 && sum.steps, "a speaker's one step added to the text's "
                                                                           "steps leaves them the text's");
    Check(!paths.outputs.at(g.ids.at("Voice")).origin && !paths.outputs.at(g.ids.at("Voice")).steps,
          "one vector per row is no sequence");
    const auto& values = paths.outputs.at(g.ids.at("Values"));
    Check(values.origin == text_pin && !values.steps && values.windows.size() == 1,
          "[T, 1] squeezed to [T] is still one value a step of the text after the window");
    const auto& made = Into(paths, g, "Frames");
    Check(made.origin == audio_pin && made.steps && made.windows.empty() && made.longest == 12,
          "a Length Regulator's frames begin a sequence that counts as the audio's");
    Check(paths.differences.empty(), "and meet the audio's own frames without a difference");
}

}  // namespace

int main() {
    try {
        CheckLimits();
        CheckClosedForm();
        CheckBranches();
        CheckMerges();
        CheckConvSteps();
        CheckParts();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Sequence paths passed\n";
    return 0;
}
