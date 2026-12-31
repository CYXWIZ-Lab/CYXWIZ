#include "studio_controlled_replay.h"
#include "studio_pin_binding.h"
#include "studio_replay_detail.h"
#include "debug_host_read.h"
#include "layer_capture_store.h"
#include "loss_node_types.h"
#include "model_builder.h"
#include "studio_capture_device.h"
#include "algorithms/arrayfire_matmul.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz::controlled {
Recipe Describe(StudioRecording graph, const std::vector<gui::MLNode>& nodes) {
    Recipe recipe{std::move(graph)};
    for (const auto& node : nodes)
        if (IsBuiltInLossNodeType(node.type))
            recipe.losses.emplace(node.id, node.parameters);
        else if (node.type == gui::NodeType::MultiHeadAttention || node.type == gui::NodeType::LSTM ||
                 node.type == gui::NodeType::TransformerDecoder || node.type == gui::NodeType::CyxTransformerDecoder)
            recipe.sequences.emplace(node.id, node.parameters);
    return recipe;
}

size_t Result::ValueBytes() const {
    size_t bytes = targets.size() * sizeof(int);
    for (const auto& c : path)
        bytes += sizeof(float) * (c.saved_in.size() + c.saved_out.size() + c.input.size() + c.output.size() +
                                  c.trial_in.size() + c.trial_out.size());
    for (const auto& h : heads)
        for (const auto* s : {&h.base, &h.trial})
            bytes += sizeof(float) * (s->probability.size() + s->loss.size()) + sizeof(int) * s->prediction.size();
    return bytes;
}

namespace detail {
using Type = gui::NodeType;
using Role = CapturedTensorRole;
using Shape = std::vector<size_t>;
constexpr size_t kSnapshotBytes = 64u << 20;
constexpr size_t kElements = 1u << 20;

void Require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}
void Check(const std::atomic_bool& cancel) {
    Require(!cancel, "Cancelled. No experiment was applied.");
}

const Tensor& Get(const CapturedLayer& layer, Role role, const std::string& name) {
    const auto* t = layer.Find(role, name);
    Require(t && t->tensor.GetDataType() == DataType::Float32 &&
                std::count_if(layer.tensors.begin(), layer.tensors.end(),
                              [&](const auto& v) {
                                  return v.role == role && (role != Role::Parameter || v.name == name);
                              }) == 1,
            layer.node_name + " needs one complete float32 " + name + ".");
    return t->tensor;
}
int Port(const CapturedLayer& layer, bool output) {
    for (const auto& p : layer.ports)
        if (p.output == output && p.unavailable.empty() && p.tensor_name == (output ? "output" : "input"))
            return p.pin_id;
    return -1;
}
bool Pin(const RecordedNode& node, int id, bool output, gui::PinType type) {
    const std::array<int, 3> key{output ? 1 : 0, id, static_cast<int>(type)};
    return std::find(node.pins.begin(), node.pins.end(), key) != node.pins.end();
}

float Weight(const Recipe& recipe, const RecordedNode& node) {
    Require(node.type == int(Type::CrossEntropyLoss) && recipe.losses.count(node.id),
            node.name + " needs a supported cross-entropy objective.");
    const auto& params = recipe.losses.at(node.id);
    const auto weight = LossWeightOf(params);
    // Balanced CE depends on a training label policy which snapshots do not retain.
    const auto mode = params.find("class_weight");
    Require(mode == params.end() || mode->second.empty() || mode->second == "none",
            node.name + " needs unweighted classes.");
    TrainingConfiguration config;
    config.loss_type = Type::CrossEntropyLoss;
    config.loss_params = params;
    const auto settings = ResolveLossConfiguration(config);
    Require(weight && settings.reduction == Reduction::Mean && settings.class_weights.empty() &&
                settings.ignore_index == -100 && settings.label_smoothing == 0,
            node.name + " needs mean cross-entropy without smoothing, ignored items or class weights.");
    return *weight;
}

// Prove the path from directed ports, never from layer names or visual order.
void Plan(Result& r, const Recipe& recipe, Source source, bool gradient, bool outputs_only) {
    const auto& [run, capture] = source;
    const auto graph = StudioRecording::Decode(run.studio_graph);
    const auto& options = capture.Options();
    const auto& layers = capture.Layers();
    Require(!layers.empty() && layers.size() <= 128 && !capture.Truncated() &&
                capture.BytesHeld() <= kSnapshotBytes,
            "Choose a complete snapshot with up to 128 calls and 64 MiB.");
    const auto match = MatchStudioGraph(graph, recipe.graph, layers.front().node_id);
    Require(match.allowed, match.reason + ". Open the original graph and check again.");
    Require(options.selection.project == graph.project && options.selection.revision == graph.revision,
            "The capture belongs to a different project or revision.");
    const size_t rows = options.samples;
    const bool cox = gradient && std::any_of(graph.nodes.begin(), graph.nodes.end(), [](const auto& node) {
        return Type(node.type) == Type::CoxLoss;
    });
    Require(rows && rows <= 4096, "Choose a fixed evaluation of up to 4096 items.");
    if (!outputs_only)
        Require((cox || !run.regression) && run.label_values.size() <= 4096 &&
                ((run.label_shape == Shape{rows} && run.label_values.size() == rows) ||
                 (run.label_shape.size() == 2 && run.label_shape[0] == rows && run.label_shape[1] <= 4096 &&
                  run.label_values.size() == rows * run.label_shape[1])),
            cox ? "Choose a fixed evaluation with complete time and event labels."
                : "Choose a fixed evaluation snapshot with complete class labels.");
    Require(run.module_nodes.size() == layers.size(), "Missing or repeated calls. Capture every layer once.");
    r.snapshot_bytes = capture.BytesHeld();
    std::map<int, int> seen;
    int loader = -1;
    size_t elements = 0;
    for (const auto& l : layers) {
        const auto* node = graph.Find(l.node_id);
        Require(node && l.module_index < run.module_nodes.size() &&
                    run.module_nodes[l.module_index] == l.node_id && !l.invocation && !seen.count(l.node_id),
                l.node_name + " has a missing or ambiguous call identity.");
        const auto type = Type(node->type);
        Require(type != Type::Dropout, node->name + " needs recorded random state.");
        Require(type != Type::LSTM && type != Type::GRU, node->name + " needs recorded recurrent state.");
        Require(type == Type::Dense || type == Type::ReLU,
                node->name + " is outside the Dense and ReLU evaluator.");
        Call c;
        c.node = node->id;
        c.name = node->name;
        c.relu = type == Type::ReLU;
        c.in = Port(l, false);
        c.out = Port(l, true);
        if ((gradient || outputs_only) && l.ports.size() == 2 && c.in == -1 && c.out == -1 &&
            std::all_of(l.ports.begin(), l.ports.end(), [](const CapturedPort& p) {
                return p.pin_id == -1 && p.unavailable.empty() && p.tensor_name == (p.output ? "output" : "input");
            }) && l.ports[0].output != l.ports[1].output) {
            c.in = StudioBoundaryPin(graph, *node, true);
            c.out = StudioBoundaryPin(graph, *node, false);
        }
        Require(l.ports.size() == 2 && Pin(*node, c.in, false, gui::PinType::Tensor) &&
                    Pin(*node, c.out, true, gui::PinType::Tensor),
                c.name + " needs separate input and output pins.");
        const auto& in = Get(l, Role::Input, "input").Shape();
        const auto& out = Get(l, Role::Output, "output").Shape();
        Require(in.size() == 2 && out.size() == 2 && in[0] == rows && out[0] == rows && in[1] && out[1] &&
                    in[1] <= kElements && out[1] <= kElements &&
                    (elements += rows * (in[1] + out[1])) <= kElements,
                c.name + " needs [items, features] tensors within the inspection limit.");
        if (c.relu)
            Require(in == out, c.name + " changed shape.");
        else {
            Require(Get(l, Role::Parameter, "weight").Shape() == Shape{out[1], in[1]} &&
                        Get(l, Role::Parameter, "bias").Shape() == Shape{out[1]},
                    c.name + " parameter shapes differ.");
        }
        int inputs = 0;
        for (const auto& e : graph.edges)
            if (e[2] == c.node) {
                const auto* from = graph.Find(e[0]);
                Require(from && ++inputs == 1 && e[3] == c.in && Pin(*from, e[1], true, gui::PinType::Tensor),
                        c.name + " has an ambiguous input.");
                if ((gradient || outputs_only) && seen.empty() && Type(from->type) == Type::Normalize) {
                    // Probe only the already prepared input. Verify its unique loader.
                    const RecordedNode* origin = nullptr;
                    for (const auto& wire : graph.edges)
                        if (wire[2] == from->id) {
                            Require(!origin && graph.Find(wire[0]) && Type(graph.Find(wire[0])->type) == Type::DataLoader &&
                                    Pin(*graph.Find(wire[0]),wire[1],true,gui::PinType::Tensor) &&
                                    Pin(*from,wire[3],false,gui::PinType::Tensor), "Ambiguous prepared input.");
                            origin = graph.Find(wire[0]);
                        }
                    Require(origin != nullptr, "Missing data input.");
                    loader = origin->id;
                } else if (from->type == int(Type::DataLoader)) {
                    Require(loader < 0, "This experiment needs one shared data input.");
                    loader = from->id;
                } else {
                    Require(seen.count(e[0]) && r.path[seen.at(e[0])].out == e[1],
                            c.name + " is missing a captured predecessor.");
                    c.parent = seen.at(e[0]);
                    Require(Get(layers[c.parent], Role::Output, "output").Shape() == in,
                            c.name + " input shape differs.");
                }
            }
        Require(inputs == 1, c.name + " needs a connected input.");
        seen.emplace(c.node, int(r.path.size()));
        r.path.push_back(std::move(c));
    }
    // A forward comparison ends at the model outputs, before the loss and optimizer.
    if (outputs_only)
        return;
    size_t scores = 0;
    int labels = -1, optimizer = -1;
    std::vector<int> uses(layers.size());
    for (const auto& c : r.path)
        if (c.parent >= 0)
            ++uses[c.parent];
    for (const auto& n : graph.nodes) {
        if (!IsBuiltInLossNodeType(Type(n.type)))
            continue;
        Head h;
        h.node = n.id;
        h.name = n.name;
        if (cox) {
            Require(Type(n.type) == Type::CoxLoss && r.heads.empty() && recipe.losses.count(n.id),
                    "Cox checks need a single recorded objective.");
            auto weight = LossWeightOf(recipe.losses.at(n.id));
            Require(weight && *weight == 1, "Cox checks require a unit loss weight.");
            h.base.weight = 1;
        } else h.base.weight = Weight(recipe, n);
        int inputs = 0, outputs = 0;
        for (const auto& e : graph.edges) {
            if (e[2] == n.id) {
                ++inputs;
                if (e[0] == loader && Pin(n, e[3], false, gui::PinType::Labels) &&
                    Pin(*graph.Find(loader), e[1], true, gui::PinType::Labels)) {
                    Require(labels == -1 || e[1] == labels, "Heads require identical target pins.");
                    labels = e[1];
                } else {
                    Require(h.source < 0 && seen.count(e[0]) && r.path[seen.at(e[0])].out == e[1] &&
                                Pin(n, e[3], false, gui::PinType::Tensor),
                            n.name + " needs an exact logits pin.");
                    h.source = seen.at(e[0]);
                }
            }
            if (e[0] == n.id) {
                Require(Pin(n, e[1], true, gui::PinType::Loss) && (optimizer < 0 || optimizer == e[2]),
                        "The losses do not share an optimizer.");
                optimizer = e[2];
                ++outputs;
            }
        }
        Require(inputs == 2 && outputs == 1 && h.source >= 0 && labels >= 0 && r.heads.size() < 16,
                n.name + " needs one prediction and one target on a shared objective (up to 16 heads).");
        ++uses[h.source];
        const auto classes = Get(layers[h.source], Role::Output, "output").Shape()[1];
        if (cox) {
            Require(classes == 1 && run.label_shape == Shape{rows, 2},
                    "Cox needs one log risk and a time and event pair per fixed item.");
            r.heads.push_back(std::move(h));
            continue;
        }
        Require(classes >= 2 && classes <= 4096 && (scores += rows * classes) <= kElements &&
                    (run.label_values.size() == rows || run.label_values.size() == rows * classes),
                n.name + " has incompatible class dimensions.");
        std::vector<int> target;
        for (size_t i = 0; i < rows; ++i) {
            int t = sample_trace::Target(run.label_values, rows, i, classes);
            Require(t >= 0, "Every fixed item needs a valid class index or one-hot label.");
            target.push_back(t);
        }
        Require(r.targets.empty() || r.targets == target, "The heads have different targets.");
        r.targets = std::move(target);
        r.heads.push_back(std::move(h));
    }
    Require(!r.heads.empty(), "No supported classification loss is connected.");
    for (size_t i = 0; i < layers.size(); ++i) {
        Require(uses[i] > 0, r.path[i].name + " has no verified route to a loss.");
        auto& c = r.path[i];
        c.branch = c.parent >= 0 && uses[c.parent] > 1;
    }
}

std::vector<float> Saved(const Tensor& value) {
    // These private tensors were loaded from disk with their host storage current.
    const auto* first = value.ReadData<float>();
    return {first, first + value.NumElements()};
}

std::vector<float> ReadMatrix(Result& r, const af::array& a) {
    std::vector<float> values(a.elements());
    ReadDebugValues(af::flat(af::transpose(a)), values.data(), "controlled_replay", "fixed evaluation");
    r.read_bytes += values.size() * sizeof(float);
    return values;
}

void Compare(Result& r, int index, bool output) {
    const auto& c = r.path[index];
    const auto& saved = output ? c.saved_out : c.saved_in;
    const auto& actual = output ? c.output : c.input;
    Require(actual.size() == saved.size(), c.name + " returned the wrong number of elements.");
    for (size_t i = 0; i < actual.size(); ++i) {
        double error = std::abs(double(actual[i]) - saved[i]);
        if (!std::isfinite(error))
            error = std::numeric_limits<double>::infinity();
        r.peak = std::max(r.peak, error);
        ++r.compared;
        if (!r.mismatch && error > kTolerance)
            r.mismatch = Difference{index, output, i};
    }
}

af::array Forward(const CapturedLayer& layer, const af::array& x, bool relu) {
    if (relu)
        return af::max(x, 0.0f);
    const auto w = Get(layer, Role::Parameter, "weight").GetArrayRowMajor2D();
    const auto b = Get(layer, Role::Parameter, "bias").GetSemanticArray();
    return DeviceMatMulNT(x, w) + af::tile(af::moddims(b, 1, w.dims(0)), unsigned(x.dims(0)), 1);
}

// Stable, unreduced CE for the verified hard labels. Pack the per-item loss
// with the probabilities to make a single attributed read per affected head.
Scores Score(Result& r, const af::array& logits, float weight) {
    const auto rows = unsigned(logits.dims(0)), classes = unsigned(logits.dims(1));
    const auto shifted = logits - af::tile(af::max(logits, 1), 1, classes);
    const auto ex = af::exp(shifted);
    const auto denom = af::sum(ex, 1);
    const af::array indices(rows, r.targets.data());
    const auto correct = af::range(logits.dims(), 1, s32) == af::tile(indices, 1, classes);
    const auto loss = af::log(denom) - af::sum(shifted * correct.as(f32), 1);
    auto packed = ReadMatrix(r, af::join(1, ex / af::tile(denom, 1, classes), loss));
    Scores s;
    s.weight = weight;
    for (size_t i = 0; i < rows; ++i) {
        auto begin = packed.begin() + i * (classes + 1);
        auto end = begin + classes;
        Require(std::isfinite(*end), "Non-finite cross-entropy. The experiment was discarded.");
        s.probability.insert(s.probability.end(), begin, end);
        s.prediction.push_back(int(std::max_element(begin, end) - begin));
        s.loss.push_back(*end);
        s.mean += *end;
    }
    s.mean /= rows;
    return s;
}

Values Baseline(Result& r, Source source, const std::atomic_bool& cancel) {
    Values outputs;
    for (int i = 0; i < int(r.path.size()); ++i) {
        Check(cancel);
        auto& c = r.path[i];
        const auto& l = source.capture.Layers()[i];
        const auto& in = Get(l, Role::Input, "input");
        c.saved_in = Saved(in);
        c.saved_out = Saved(Get(l, Role::Output, "output"));
        const auto x = c.parent < 0 ? in.GetArrayRowMajor2D() : outputs[c.parent];
        c.input = c.parent < 0 ? c.saved_in : r.path[c.parent].output;
        outputs.push_back(Forward(l, x, c.relu));
        c.output = ReadMatrix(r, outputs.back());
        Compare(r, i, false);
        Compare(r, i, true);
    }
    Require(!r.mismatch, "The unchanged calculation differs from the recording.");
    return outputs;
}

void VerifyReference(Result& r, const Recipe& recipe, Source src, Source ref, const std::atomic_bool& cancel) {
    Result other;
    Plan(other, recipe, ref);
    Require(src.run.run_id != ref.run.run_id, "Choose a second recording.");
    Require(other.path.size() == r.path.size() && src.run.label_shape == ref.run.label_shape &&
                src.run.label_values == ref.run.label_values && src.run.item_names == ref.run.item_names &&
                src.run.class_names == ref.run.class_names &&
                src.run.trace.evaluation_rows == ref.run.trace.evaluation_rows &&
                src.run.trace.evaluation_parts == ref.run.trace.evaluation_parts,
            "Reference items, order or labels differ.");
    for (size_t i = 0; i < r.path.size(); ++i) {
        Check(cancel);
        const auto& a = src.capture.Layers()[i];
        const auto& b = ref.capture.Layers()[i];
        const auto& c = r.path[i];
        Require(a.SameCall(b) && c.in == other.path[i].in && c.out == other.path[i].out,
                c.name + " reference call or pins differ.");
        Require(Get(a, Role::Input, "input").Shape() == Get(b, Role::Input, "input").Shape() &&
                    Get(a, Role::Output, "output").Shape() == Get(b, Role::Output, "output").Shape(),
                c.name + " reference shape differs.");
        if (c.parent < 0)
            Require(c.saved_in == Saved(Get(b, Role::Input, "input")), "Reference inputs differ.");
        if (!c.relu)
            for (const char* name : {"weight", "bias"}) {
                const auto& left = Get(a, Role::Parameter, name);
                const auto& right = Get(b, Role::Parameter, name);
                const auto* first = left.ReadData<float>();
                Require(std::equal(first, first + left.NumElements(), right.ReadData<float>()),
                        c.name + " reference parameters differ.");
            }
    }
    Baseline(other, ref, cancel);
    r.read_bytes += other.read_bytes;
    r.snapshot_bytes += other.snapshot_bytes;
}

void Experiment(Result& r, Source source, Values outputs, Edit edit, std::optional<Source> ref,
                const std::atomic_bool& cancel, int observed) {
    bool found = false;
    for (size_t i = 0; i < r.path.size(); ++i) {
        Check(cancel);
        auto& c = r.path[i];
        const bool mask = edit.mode == Mode::Mask && c.node == edit.node && c.in == edit.pin && c.branch;
        const bool replace = edit.mode == Mode::Replace && c.node == edit.node && c.out == edit.pin && c.relu;
        found |= mask || replace;
        const bool upstream = c.parent >= 0 && r.path[c.parent].changed;
        c.changed = mask || replace || upstream;
        if (!c.changed && c.node != observed)
            continue;
        if (!c.changed) {
            const auto& layer = source.capture.Layers()[i];
            const auto input = c.parent < 0 ? Get(layer, Role::Input, "input").GetArrayRowMajor2D()
                                            : outputs[c.parent];
            outputs[i] = Forward(layer, input, c.relu);
        } else if (replace) {
            outputs[i] = Get(ref->capture.Layers()[i], Role::Output, "output").GetArrayRowMajor2D();
            c.trial_in = c.input;
        } else {
            const auto x = mask ? af::constant(0, outputs[c.parent].dims(), f32) : outputs[c.parent];
            c.trial_in = mask ? std::vector<float>(c.input.size(), 0) : r.path[c.parent].trial_out;
            outputs[i] = Forward(source.capture.Layers()[i], x, c.relu);
        }
        c.trial_out = ReadMatrix(r, outputs[i]);
        Require(std::all_of(c.trial_out.begin(), c.trial_out.end(), [](float v) { return std::isfinite(v); }),
                c.name + " produced a non-finite result.");
    }
    for (auto& h : r.heads) {
        const auto& call = r.path[h.source];
        h.trial = call.changed || call.node == observed ? Score(r, outputs[h.source], h.base.weight) : h.base;
        if (edit.mode == Mode::Weight && h.node == edit.node) {
            Require(std::isfinite(edit.weight) && edit.weight >= 0 &&
                        std::isfinite(edit.weight * float(h.base.mean)),
                    "Choose a finite, non-negative weight.");
            h.trial.weight = edit.weight;
            found = true;
        }
    }
    Require(found, "Select a recorded branch input, loss or ReLU output.");
    Check(cancel);
    r.applied = true;
}

Loaded Open(const std::string& run, const std::string& label, const std::atomic_bool& cancel) {
    Check(cancel);
    const auto timing = ReadCaptureTiming(run, label);
    Require(timing && timing->payload && timing->payload <= kSnapshotBytes,
            "A complete saved evaluation snapshot of at most 64 MiB is required.");
    auto record = LoadTrainingRunRecord(run);
    Require(record &&
                std::any_of(record->epochs.begin(), record->epochs.end(),
                            [&](const auto& e) { return e.epoch > 0 && EpochCaptureLabel(e.epoch) == label; }),
            "Select a saved fixed evaluation epoch.");
    Check(cancel);
    auto capture = LoadLayerCapture(run, label);
    Require(capture && timing->payload == capture->BytesHeld(),
            "The saved tensor files are missing or incomplete.");
    return {std::move(*record), std::move(capture)};
}
} // namespace detail

using namespace detail;

Result Evaluate(const Recipe& recipe, Source fixed, Edit edit, std::optional<Source> reference,
                const std::atomic_bool& cancel) {
    return detail::EvaluateObserved(recipe, fixed, edit, reference, cancel, -1);
}

Result detail::EvaluateObserved(const Recipe& recipe, Source fixed, Edit edit, std::optional<Source> reference,
                                const std::atomic_bool& cancel, int observed) {
    Result r;
    try {
        Check(cancel);
        const auto backend = af::getActiveBackend();
        r.device = backend == AF_BACKEND_CUDA ? "CUDA" : backend == AF_BACKEND_OPENCL ? "OpenCL" : "CPU";
        r.device += " " + std::to_string(af::getDevice());
        Plan(r, recipe, fixed);
        auto outputs = Baseline(r, fixed, cancel);
        for (auto& h : r.heads)
            h.base = Score(r, outputs[h.source], h.base.weight);
        Check(cancel);
        r.verified = true;
        if (edit.mode == Mode::Replace) {
            Require(reference.has_value(),
                    "Choose a compatible reference with a complete recording at this epoch.");
            VerifyReference(r, recipe, fixed, *reference, cancel);
        }
        if (edit.mode != Mode::Verify)
            Experiment(r, fixed, std::move(outputs), edit, reference, cancel, observed);
    } catch (const af::exception&) {
        r.error = "The selected device could not evaluate this snapshot.";
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    if (cancel)
        return Result{"Cancelled."};
    if (!r.applied) {
        for (auto& c : r.path) {
            c.changed = false;
            c.trial_in.clear();
            c.trial_out.clear();
        }
        for (auto& h : r.heads)
            h.trial = {};
    }
    if (!r.verified)
        r.heads.clear();
    return r;
}

Result Read(const Request& request, const std::atomic_bool& cancel) {
    const auto start = std::chrono::steady_clock::now();
    try {
        const StudioCaptureDevice device;
        Require(device.Ready(), "The selected device is unavailable.");
        const auto fixed = Open(request.run, request.label, cancel);
        std::optional<Loaded> ref;
        std::optional<Source> source;
        if (request.edit.mode == Mode::Replace) {
            try {
                ref.emplace(Open(request.reference_run, request.reference_label, cancel));
                source.emplace(ref->View());
            } catch (const std::exception&) {
                // A missing reference cannot invalidate an independently reproducible baseline.
                Check(cancel);
            }
        }
        auto result = Evaluate(request.recipe, fixed.View(), request.edit, source, cancel);
        result.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return result;
    } catch (const af::exception&) {
        return Result{"Could not open the recording on this device."};
    } catch (const std::exception& e) {
        return Result{e.what()};
    }
}
} // namespace cyxwiz::controlled
