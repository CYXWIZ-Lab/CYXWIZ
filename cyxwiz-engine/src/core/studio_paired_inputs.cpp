#include "studio_paired_inputs.h"
#include "debug_host_read.h"
#include "recurrent_configuration_policy.h"
#include "sequence_layer_dimensions.h"
#include "studio_capture_device.h"
#include "studio_pin_binding.h"
#include "studio_replay_detail.h"
#include "transformer_module_options.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cyxwiz/sequence_replay.h>
#include <limits>

namespace cyxwiz::paired {
using namespace controlled::detail;
using std::to_string;

bool Tolerance::Valid() const {
    return std::isfinite(absolute) && std::isfinite(relative) && absolute >= 0 && relative >= 0 &&
           absolute <= 1 && relative <= 1;
}
double Tolerance::Limit(double a) const {
    return absolute + relative * std::abs(a);
}

size_t Result::ValueBytes() const {
    size_t bytes = labels.size() * sizeof(int) + features.size() * sizeof(float);
    for (const auto &c : calls)
        bytes += (c.a.size() + c.b.size()) * sizeof(float);
    return bytes;
}
size_t Result::BRow(size_t row) const {
    return settings.mode == Mode::Rows && rows ? (row + rows - settings.position) % rows : row;
}
double Result::Difference(const Call &c, size_t i) const {
    const auto width = c.Width();
    const double d = std::abs(double(c.a[i]) - c.b[BRow(i / width) * width + i % width]);
    return std::isfinite(d) ? d : std::numeric_limits<double>::infinity();
}
Report Result::Compare(Tolerance tolerance) const {
    Report report;
    if (!complete || !tolerance.Valid())
        return report;
    for (size_t j = 0; j < calls.size(); ++j) {
        const auto &c = calls[j];
        Counts counts;
        counts.checked = c.checked_rows * c.Width();
        for (size_t i = 0; i < counts.checked; ++i) {
            const double d = Difference(c, i);
            if (!std::isfinite(d) || d > tolerance.Limit(c.a[i])) {
                ++counts.different;
                if (!report.first)
                    report.first = Point{j, i};
            }
            counts.peak = std::max(counts.peak, d);
        }
        report.checked += counts.checked;
        report.different += counts.different;
        report.peak = std::max(report.peak, counts.peak);
        report.path.push_back(counts);
    }
    return report;
}

namespace {
using Type = gui::NodeType;
using Role = CapturedTensorRole;
using Shape = std::vector<size_t>;
using Parameters = std::map<std::string, std::string>;

void Validate(const controlled::Recipe &recipe, controlled::Source src) {
    const auto &layers = src.capture.Layers();
    const auto graph = StudioRecording::Decode(src.run.studio_graph);
    const auto &selection = src.capture.Options().selection;
    Require(!layers.empty() && layers.size() <= 128 && !src.capture.Truncated() &&
                src.capture.BytesHeld() <= (64u << 20),
            "Choose a complete snapshot with up to 128 calls and 64 MiB.");
    auto match = MatchStudioGraph(graph, recipe.graph, layers.front().node_id);
    Require(match.allowed, match.reason + ". Open the original graph and check again.");
    Require(selection.project == graph.project && selection.revision == graph.revision,
            "The saved evaluation belongs to a different project or graph revision.");
    const auto &ids = src.run.module_nodes;
    Require(!ids.empty() && ids.size() <= 128, "The recording needs a complete module list.");
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto *n = graph.Find(ids[i]);
        if (!n)
            continue;
        const std::string call = "Call " + to_string(i + 1) + " of " + to_string(ids.size()) + " · " +
                                 n->name + " #" + to_string(n->id);
        int pin = StudioBoundaryPin(graph, *n, true);
        const auto count = std::count_if(layers.begin(), layers.end(), [&](auto &l) {
            return l.module_index == i && l.node_id == ids[i] && !l.invocation;
        });
        Require(count == 1, call + (pin >= 0 ? " IN " + to_string(pin) : "") +
                                " is missing or ambiguous. Record all calls again.");
        const auto& layer = *std::find_if(layers.begin(), layers.end(), [&](const auto& l) {
            return l.module_index == i && l.node_id == ids[i] && !l.invocation;
        });
        Require(layer.Find(Role::Input, "input") != nullptr,
                call + (pin >= 0 ? " IN " + to_string(pin) : "") + " is missing. Record all inputs again.");
        Require(Type(n->type) != Type::Dropout, call + " needs recorded random state.");
    }
}

void Rows(Result &out, controlled::Result &plan, const controlled::Recipe &recipe, controlled::Source src,
          const std::atomic_bool &cancel) {
    for (const auto &node : recipe.graph.nodes)
        Require(Type(node.type) != Type::CoxLoss,
                "Cox rows share a risk set. Choose an independent classification "
                "objective.");
    Plan(plan, recipe, src, true);
    const size_t n = out.rows = out.samples = plan.targets.size();
    Require(n >= 2, "Row alignment needs at least two saved items.");
    auto &shift = out.settings.position;
    if (!shift)
        shift = 1;
    Require(shift < n, "Choose a rotation smaller than the batch.");
    auto a = Baseline(plan, src, cancel);
    out.labels = plan.targets;
    Values b;
    // B row i contains original row (i+shift) modulo the batch. Retain raw B
    // order so the inspector can show the actual coordinates on both sides.
    const af::array order = (af::range(af::dim4(n), 0, u32) + unsigned(shift)) % unsigned(n);
    for (size_t j = 0; j < plan.path.size(); ++j) {
        Check(cancel);
        auto &c = plan.path[j];
        const auto &layer = src.capture.Layers()[j];
        auto x = c.parent < 0 ? af::lookup(Get(layer, Role::Input, "input").GetArrayRowMajor2D(), order, 0)
                              : b[c.parent];
        b.push_back(Forward(layer, x, c.relu));
        out.calls.push_back(
            {c.node, c.out, c.name, n, n, false, std::move(c.output), ReadMatrix(plan, b.back())});
    }
    // Apply the permutation before evaluating CE. Reordering precomputed
    // loss values would hide a mismatch between predictions and targets.
    for (auto &h : plan.heads) {
        Check(cancel);
        plan.targets = out.labels;
        auto base = Score(plan, a[h.source], h.base.weight);
        if (!out.settings.freeze_labels)
            std::rotate(plan.targets.begin(), plan.targets.begin() + shift, plan.targets.end());
        auto trial = Score(plan, b[h.source], h.base.weight);
        out.calls.push_back({h.node, -1, h.name, n, n, true, std::move(base.loss), std::move(trial.loss)});
    }
}

std::unique_ptr<Module> Restore(Result &out, Type type, const Parameters &params, const CapturedLayer &l,
                                size_t width, size_t steps) {
    std::unique_ptr<Module> module;
    {
        ParameterRestoreScope scope;
        if (type == Type::LSTM) {
            Require(out.settings.mode == Mode::Reset, "Choose an attention call for the masking check.");
            auto integer = [&](const char *key, int fallback) {
                auto i = params.find(key);
                return i == params.end() || i->second.empty() ? fallback : std::stoi(i->second);
            };
            auto flag = [&](const char *key) {
                const auto i = params.find(key);
                const auto s =
                    i == params.end() ? "" : recurrent_configuration_policy_detail::TrimLower(i->second);
                return s == "true" || s == "1" || s == "yes";
            };
            int h = integer("hidden_size", kDefaultRecurrentWidth), count = integer("num_layers", 1);
            const bool bi = flag("bidirectional");
            Require(h > 0 && h <= 2048 && count > 0 && count <= 16 &&
                        size_t(h) * count * (width + 3 * h) * (bi ? 2 : 1) <= (1u << 20) &&
                        out.samples * steps * h * count * (bi ? 2 : 1) <= (1u << 19),
                    "Choose a smaller LSTM recording.");
            module = std::make_unique<LSTMModule>(width, h, count, bi, flag("return_sequences"),
                                                  RecurrentDropout(params));
        } else {
            Require(out.settings.mode == Mode::Future || out.settings.mode == Mode::Padding,
                    "Choose an LSTM call for reset.");
            TransformerConfiguration cfg;
            if (auto error = ResolveTransformerConfiguration(type, params, cfg))
                throw std::runtime_error(*error);
            bool mha = type == Type::MultiHeadAttention;
            Require(mha || type == Type::TransformerDecoder || type == Type::CyxTransformerDecoder,
                    "Choose a self-attention or decoder call.");
            Require(cfg.model_width == width && cfg.num_heads > 0 && width <= 1024 &&
                        out.samples * steps * steps * cfg.num_heads <= (1u << 22) &&
                        (mha || (cfg.repeat <= 8 && cfg.feedforward_width <= 4096 &&
                                 out.samples * steps * cfg.feedforward_width * cfg.repeat <= (1u << 21) &&
                                 width * (width + cfg.feedforward_width) * cfg.repeat <= (1u << 21))),
                    "Check the recorded width, or choose a smaller attention recording.");
            out.causal = !mha || cfg.causal;
            out.window = cfg.sliding_window;
            if (out.settings.mode == Mode::Future)
                Require(out.causal, "Bidirectional attention can read future keys. "
                                    "Choose a causal call.");
            else
                Require(mha && !out.window, "This call does not consume a key padding mask.");
            if (mha)
                module = std::make_unique<MultiHeadAttentionModule>(
                    width, cfg.num_heads, cfg.dropout, cfg.use_bias, ToMultiHeadAttentionOptions(cfg));
            else
                module = std::make_unique<TransformerDecoderModule>(
                    width, cfg.num_heads, cfg.feedforward_width, cfg.dropout, cfg.norm_first, cfg.ffn_dropout,
                    ToTransformerBlockOptions(cfg));
        }
    }
    std::map<std::string, Tensor> weights;
    const auto expected = module->GetParameters();
    Require(!expected.empty(), "No restorable parameters.");
    for (const auto &[name, tensor] : expected) {
        const auto &saved = Get(l, Role::Parameter, name);
        Require(saved.Shape() == tensor.Shape(), "Parameter shape changed for " + name + ".");
        weights.emplace(name, saved);
    }
    module->SetParameters(weights);
    module->SetTraining(false);
    return module;
}

// Replay a single verified block at its recorded input boundary. This does
// not assume that unrelated upstream or downstream modules are replayable.
void Sequence(Result &out, const controlled::Recipe &recipe, controlled::Source src,
              const std::atomic_bool &cancel) {
    auto &s = out.settings;
    const auto &g = recipe.graph;
    const auto *node = g.Find(s.node);
    Require(node && recipe.sequences.count(s.node), "Select a saved sequence call in the original graph.");
    const auto &layers = src.capture.Layers();
    auto match = [&](auto &l) { return l.node_id == s.node; };
    Require(std::count_if(layers.begin(), layers.end(), match) == 1,
            "The selected call is missing or repeated.");
    const auto &l = *std::find_if(layers.begin(), layers.end(), match);
    Require(!l.invocation && l.module_index < src.run.module_nodes.size() &&
                src.run.module_nodes[l.module_index] == s.node,
            "The selected call does not match the recorded module.");
    const int pin = StudioBoundaryPin(g, *node, false), in = StudioBoundaryPin(g, *node, true);
    Require(pin >= 0 && in >= 0 && l.ports.size() == 2 &&
                std::count_if(g.edges.begin(), g.edges.end(), [&](auto &e) { return e[2] == s.node; }) == 1,
            "This check needs a single input and output. Explicit state or "
            "multiple inputs need their own recording.");
    for (const auto &port : l.ports)
        Require(port.unavailable.empty() && port.tensor_name == (port.output ? "output" : "input") &&
                    (port.pin_id < 0 || port.pin_id == (port.output ? pin : in)),
                "The recorded pins do not match the sequence call.");
    const auto &x = Get(l, Role::Input, "input");
    const auto &y = Get(l, Role::Output, "output");
    const auto &dims = x.Shape();
    Require(dims.size() == 3 && dims[0] && dims[0] == src.capture.Options().samples && dims[0] <= 4096 &&
                dims[1] && dims[1] <= 4096 && dims[2] && dims[2] <= 4096 && x.NumElements() <= (1u << 20) &&
                y.NumElements() <= (1u << 20),
            "Choose a batch-first [items, steps, features] capture within the "
            "inspection limit.");
    const size_t n = out.samples = dims[0], steps = out.rows = dims[1], width = dims[2];
    Require(s.sample < n, "Choose an item inside the saved batch.");
    Require((y.Shape().size() == 3 && y.Shape()[0] == n && y.Shape()[1] == steps && y.Shape()[2]) ||
                (s.mode == Mode::Reset && y.Shape().size() == 2 && y.Shape()[0] == n && y.Shape()[1]),
            "The saved output does not preserve the selected sequence.");
    for (const auto &t : l.tensors)
        Require(t.role != Role::State || t.name == "effective_lengths",
                "Explicit initial state needs a matching state recording.");
    std::shared_ptr<const SequenceLengths> lengths;
    out.length = steps;
    if (auto *entry = l.Find(Role::State, "effective_lengths")) {
        const auto &v = entry->tensor;
        Require(v.Shape() == Shape{n} && v.GetDataType() == DataType::Int32, "Invalid length metadata.");
        auto *a = v.ReadData<int32_t>();
        for (size_t i = 0; i < n; ++i)
            Require(a[i] >= 0 && size_t(a[i]) <= steps, "A saved length is out of range.");
        out.length = a[s.sample];
        lengths = std::make_shared<SequenceLengths>(v, steps);
    }
    Require(out.length > 0, "This item has no real positions. Choose another item.");
    if (s.mode == Mode::Padding) {
        Require(bool(lengths), "No effective lengths recorded. Record padded "
                               "attention again. Zeros do not identify padding.");
        if (!s.position)
            s.position = out.length;
        Require(s.position >= out.length && s.position < steps, "Choose a padded key on a shorter item.");
    } else if (s.mode == Mode::Future) {
        if (!s.position && out.length > 1)
            s.position = out.length - 1;
        Require(s.position && s.position < out.length,
                "Choose a later real key with at least one earlier query.");
    }
    auto module = Restore(out, Type(node->type), recipe.sequences.at(s.node), l, width, steps);
    auto run = [&](const Tensor &input) {
        Check(cancel);
        if (lengths) {
            auto *reader = dynamic_cast<WindowedSequenceLengthReader *>(module.get());
            Require(reader != nullptr, "This module cannot consume saved lengths.");
            reader->SetSequenceLengths(lengths);
        }
        auto value = module->Forward(input);
        Require(value.Shape() == y.Shape(), "Reconstructed output shape differs.");
        return value;
    };
    auto read = [&](const Tensor &value) {
        std::vector<float> values(value.NumElements());
        ReadDebugValues(value.GetRowMajorFlatArray(), values.data(), "paired_inputs", "sequence output");
        out.read_bytes += values.size() * sizeof(float);
        return values;
    };
    const auto *saved_input = x.ReadData<float>();
    for (size_t i = 0; i < steps; ++i)
        out.features.push_back(saved_input[(s.sample * steps + i) * width]);
    auto original = read(run(x));
    auto *saved = y.ReadData<float>();
    for (size_t i = 0; i < original.size(); ++i) {
        const double d = std::abs(double(original[i]) - saved[i]);
        out.peak = std::max(out.peak, d);
        ++out.compared;
        if (!std::isfinite(d) || d > controlled::kTolerance)
            throw std::runtime_error(
                "Baseline mismatch at " + node->name + " #" + to_string(s.node) + " OUT " + to_string(pin) +
                    ", offset " + to_string(i) + ". Check the original weights and mask.");
    }
    std::vector<float> trial;
    if (s.mode == Mode::Reset) {
        // An independent window intervenes between A and B. Never reuse A's
        // output tensor as the second observation.
        const auto input = x.GetSemanticArray();
        af::array other;
        if (s.prior == Prior::Opposite)
            other = -input;
        else if (s.prior == Prior::Shifted)
            other = input + .75f;
        else if (lengths) {
            auto rows = af::moddims(input, n * steps, width);
            other = af::moddims(af::lookup(rows, lengths->ReverseIndex().GetSemanticArray(), 0), input.dims());
        } else
            other = af::flip(input, 1);
        run(Tensor::FromSemanticArray(other, dims));
        trial = read(run(x));
    } else {
        const size_t index = (s.sample * steps + s.position) * width;
        out.original = saved_input[index];
        out.changed = out.original + 2.0f;
        Require(std::isfinite(out.changed) && out.changed != out.original,
                "The selected edit is not representable.");
        auto changed = x.GetRowMajorFlatArray().copy();
        changed(int(index)) = out.changed;
        trial = read(run(Tensor::FromRowMajorFlatArray(changed, dims)));
    }
    const size_t span = y.NumElements() / n, start = s.sample * span;
    const size_t rows = y.Shape().size() == 2 ? 1 : steps;
    const size_t checked = rows == 1 ? 1 : s.mode == Mode::Future ? s.position : out.length;
    out.calls.push_back({s.node,
                         pin,
                         node->name,
                         rows,
                         checked,
                         false,
                         {original.begin() + start, original.begin() + start + span},
                         {trial.begin() + start, trial.begin() + start + span}});
}
} // namespace

Result Evaluate(const controlled::Recipe &recipe, controlled::Source fixed, Settings settings,
                const std::atomic_bool &cancel) {
    Result out;
    out.settings = settings;
    controlled::Result plan;
    try {
        Check(cancel);
        const auto backend = af::getActiveBackend();
        out.device = backend == AF_BACKEND_CUDA ? "CUDA" : backend == AF_BACKEND_OPENCL ? "OpenCL" : "CPU";
        out.device += " " + to_string(af::getDevice());
        Validate(recipe, fixed);
        out.snapshot_bytes = fixed.capture.BytesHeld();
        if (settings.mode == Mode::Rows)
            Rows(out, plan, recipe, fixed, cancel);
        else
            Sequence(out, recipe, fixed, cancel);
        Check(cancel);
        out.complete = true;
    } catch (const af::exception &) {
        out.error = "The selected device could not evaluate this pair.";
    } catch (const std::exception &e) {
        out.error = e.what();
        if (plan.mismatch) {
            auto d = *plan.mismatch;
            auto &c = plan.path[d.call];
            out.error = "Baseline mismatch at " + c.name + " #" + to_string(c.node) +
                        (d.output ? " OUT " : " IN ") + to_string(d.output ? c.out : c.in) + ", offset " +
                        to_string(d.offset) + ". Restore the original capture.";
        }
    }
    if (!out.complete) {
        out.calls.clear();
        out.labels.clear();
    }
    out.compared += plan.compared;
    out.read_bytes += plan.read_bytes;
    out.peak = std::max(out.peak, plan.peak);
    return out;
}
Result Read(const controlled::Request &req, Settings settings, const std::atomic_bool &cancel) {
    const auto start = std::chrono::steady_clock::now();
    try {
        const StudioCaptureDevice device;
        Require(device.Ready(), "The selected device is unavailable.");
        auto fixed = Open(req.run, req.label, cancel);
        auto result = Evaluate(req.recipe, fixed.View(), settings, cancel);
        result.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return result;
    } catch (const af::exception &) {
        return Result{"Could not open the recording on this device."};
    } catch (const std::exception &e) {
        return Result{e.what()};
    }
}
} // namespace cyxwiz::paired
