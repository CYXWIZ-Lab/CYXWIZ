// The training-step memory estimate (model_memory_estimate.h): what it counts
// without building the model is what the built model has, for every example and
// layer type; its peak is held against real training steps on the test device;
// and looking at a model larger than the device leaves the device almost empty.
//
// How a step is measured: ArrayFire keeps what it allocated, so with its free
// buffers given back before the step, its total after it is the step's peak
// and whatever freed buffers no later tensor fitted: an upper bound. The most
// in use that a second thread sees while the step runs is a lower one.
//
// On the CPU ArrayFire's queue holds values until their work has run, how many
// depends on the machine's timing. ctest runs this with AF_SYNCHRONOUS_CALLS=1,
// the queue off: a freed value is given back at once, as on a graphics card, and
// the figures repeat. Without it the table is printed and not checked.
#include "computation_truth/test_device_selection.h"
#include "layer_family_graph_test_util.h"
#include "noise_removal_graph_test_util.h"
#include "preference_model_test_util.h"

#include "../src/core/execution_device_context.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_memory_estimate.h"
#include "../src/core/optimizer_step.h"
#include "../src/core/provider_placement.h"
#include "../src/core/weight_start.h"
#include "../../cyxwiz-backend/src/algorithms/arrayfire_backend_utils.h"

#include <arrayfire.h>
#include <cyxwiz/debug_hooks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace cyxwiz;
using namespace test::layer_families;

namespace {

constexpr double kMiB = 1024.0 * 1024.0;
int failures = 0;
int checks = 0;
bool cpu_queue = true;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (condition) return;
    ++failures;
    std::cout << "FAIL: " << message << "\n";
}

uint64_t Count(const std::vector<size_t>& shape) {
    if (shape.empty()) return 0;
    uint64_t n = 1;
    for (const size_t d : shape) n *= d;
    return n;
}

struct DeviceBytes {
    size_t total = 0, in_use = 0;
};

DeviceBytes HeldBytes() {
    DeviceBytes held;
    size_t buffers = 0, locked = 0;
    af::sync();
    af::deviceMemInfo(&held.total, &buffers, &held.in_use, &locked);
    return held;
}

// Reads what is in use over and over from a thread of its own.
class InUseWatch {
public:
    InUseWatch()
        : device_(af::getDevice()), backend_(af::getActiveBackend()), thread_([this] {
              af::setBackend(backend_);  // both are each thread's own
              af::setDevice(device_);
              while (!stop_) {
                  size_t total = 0, buffers = 0, in_use = 0, locked = 0;
                  af::deviceMemInfo(&total, &buffers, &in_use, &locked);
                  most_ = (std::max)(most_.load(), in_use);
                  ++readings_;
                  std::this_thread::yield();
              }
          }) {}
    ~InUseWatch() { Stop(); }
    size_t Stop() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
        return most_;
    }
    size_t Readings() const { return readings_; }

private:
    int device_;
    af::Backend backend_;
    std::atomic<bool> stop_{false};
    std::atomic<size_t> most_{0}, readings_{0};
    std::thread thread_;
};

// Whether the device's neural provider runs one of its layers, which then holds
// other values than its module says.
bool RunsOnProvider(const TrainingConfiguration& config) {
    const NeuralDeviceTarget target = CaptureCurrentNeuralDeviceTarget();
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (SelectLayerProvider(ProviderRequestsForLayer(config, i, target)).provider) return true;
    return false;
}

// "" when the walk says what the built model has. `config` must build.
std::string Differences(const TrainingConfiguration& config, BuiltExecutableModel& built) {
    ModelLayers layers;
    std::string error;
    if (!ReadModelLayers(config, layers, error)) return "not read: " + error;
    const auto estimate = EstimateTrainingMemory(config, layers);
    if (!estimate.available) return "not estimated: " + estimate.unavailable_reason;
    std::string wrong;
    const auto same = [&](const std::string& what, uint64_t said, uint64_t is) {
        if (said != is) wrong += what + " " + std::to_string(said) + ", built " + std::to_string(is) + "; ";
    };

    uint64_t trained = 0, kept = 0;
    std::map<std::string, uint64_t> frozen;  // by module: the largest keeps its gradients for a moment
    const auto state = built.model->GetState();
    same("tensors", layers.state.size(), state.size());
    for (size_t i = 0; i < state.size(); ++i) {
        const uint64_t elements = Count(state[i].value.Shape());
        (state[i].role == ModelStateRole::Trainable ? trained : kept) += elements;
        if (state[i].role == ModelStateRole::Frozen) frozen[state[i].name.substr(0, state[i].name.find('.'))] += elements;
        if (i >= layers.state.size()) continue;
        const CutState& said = layers.state[i];
        if (said.name != state[i].name || said.role != state[i].role || said.shape != state[i].value.Shape() ||
            said.dtype != state[i].value.GetDataType())
            wrong += "tensor " + said.name + " where the model has " + state[i].name + "; ";
    }
    same("trained elements", estimate.trained_elements, trained);
    same("state elements", estimate.state_elements, kept);
    same("optimizer tensors", estimate.optimizer_tensors_per_parameter, built.optimizer->StateTensorsPerParameter());

    uint64_t outputs = config.input_shape.empty() ? config.input_size : Count(config.input_shape);
    uint64_t caches = 0, working = 0, largest = 0;
    std::map<size_t, uint64_t> backward, layer_working;  // each layer's two gradients, its modules' own values
    std::set<size_t> seen;
    same("modules", layers.provenance.size(), built.module_provenance.size());
    for (size_t i = 0; i < built.module_provenance.size(); ++i) {
        const auto& entry = built.module_provenance[i];
        if (i < layers.provenance.size()) {
            const auto& said = layers.provenance[i];
            const auto label = [](const std::string& name) { return name.substr(0, name.find('(')); };
            if (said.module_index != entry.module_index || said.compiled_layer_index != entry.compiled_layer_index ||
                said.node_id != entry.node_id || label(said.module_name) != label(entry.module_name))
                wrong += "module " + said.module_name + " where the model has " + entry.module_name + "; ";
        }
        if (!entry.created()) continue;
        if (seen.insert(entry.compiled_layer_index).second) {
            outputs += Count(entry.output_shape);
            backward[entry.compiled_layer_index] = Count(entry.output_shape) + Count(entry.input_shape);
        }
        const Module* module = built.model->LayerModule(*entry.module_index);
        caches += module->CachedElementsPerSample(entry.input_shape);
        const uint64_t own = module->BackwardWorkingElementsPerSample(entry.input_shape);
        working = (std::max)(working, own);
        layer_working[entry.compiled_layer_index] = (std::max)(layer_working[entry.compiled_layer_index], own);
    }
    for (const int op : config.graph_op_node_ids)
        if (const auto shapes = config.graph_op_output_shapes.find(op); shapes != config.graph_op_output_shapes.end())
            for (const auto& shape : shapes->second) outputs += Count(shape);
    for (const auto& [layer, gradients] : backward) largest = (std::max)(largest, gradients + layer_working[layer]);
    uint64_t largest_frozen = 0;
    for (const auto& [module, elements] : frozen) largest_frozen = (std::max)(largest_frozen, elements);
    same("gradient bytes", estimate.gradient_bytes, (trained + largest_frozen) * 4);
    same("outputs", estimate.output_elements_per_sample, outputs);
    if (!RunsOnProvider(config)) {
        same("activations", estimate.activation_elements_per_sample, outputs + caches);
        same("backward", estimate.backward_elements_per_sample,
             config.RunsOnGraphRuntime() ? outputs + working : largest);
    }

    ModuleParameterShapes shapes;
    for (const auto& tensor : layers.state) {
        const size_t dot = tensor.name.find('.');
        shapes[std::stoul(tensor.name.substr(5, dot - 5))].emplace_back(tensor.name.substr(dot + 1), *tensor.shape);
    }
    const auto said = WeightSlots(shapes, layers.provenance), is = WeightSlots(*built.model, built.module_provenance);
    same("weight slots", said.size(), is.size());
    for (size_t i = 0; i < (std::min)(said.size(), is.size()); ++i)
        if (said[i].node_name != is[i].node_name || said[i].key_prefix != is[i].key_prefix ||
            said[i].type_label != is[i].type_label || said[i].parameters != is[i].parameters ||
            said[i].flattened_channels != is[i].flattened_channels)
            wrong += "weight slot " + said[i].key_prefix + " (" + said[i].type_label + ") where the model has " +
                     is[i].key_prefix + " (" + is[i].type_label + "); ";
    return wrong;
}

void CheckAgrees(const std::string& name, const TrainingConfiguration& config) {
    auto built = BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": not built: " + built.error_message);
    if (!built.ok()) return;
    const std::string differences = Differences(config, built);
    Check(differences.empty(), name + ": " + differences);
}

void CheckExamples() {
    size_t compared = 0, not_built = 0, refused = 0;
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(test::FindRepoRoot() / "examples"))
        if (entry.is_regular_file() && entry.path().extension() == ".cyxgraph") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    for (const auto& path : files) {
        const std::string name = path.filename().string();
        Example example;
        std::string error;
        if (!test::LoadExampleGraph(path, example.nodes, example.links, error)) {
            Check(false, name + ": " + error);
            continue;
        }
        const auto config = Compile(example.nodes, example.links);
        ModelCutContract contract;
        if (!DescribeModelCuts(config, contract, error)) {
            ++refused;
            const auto estimate = EstimateTrainingMemory(config);
            Check(!estimate.available && !estimate.unavailable_reason.empty() && estimate.total_bytes == 0,
                  name + ": a graph without a contract has no estimate, with the reason");
            continue;
        }
        auto built = BuildExecutableFromConfig(config);
        if (!built.ok()) {
            ++not_built;
            Check(!EstimateTrainingMemory(config).available, name + ": a model that does not build has no estimate");
            continue;
        }
        const std::string differences = Differences(config, built);
        if (name == "bert_sequence_classifier_contract.cyxgraph") {
            // Its classifier is built for every step's features, not the one
            // selected (test_model_cut_contract.cpp): the estimate has the
            // right [2, 32], the model [2, 256].
            Check(differences.find("tensor layer5.weight") != std::string::npos, name + " no longer differs");
            continue;
        }
        Check(differences.empty(), name + ": " + differences);
        ++compared;
    }
    std::cout << "  " << compared << " examples compared with their models, " << not_built << " not built, " << refused
              << " refused\n";
    Check(compared >= 56, "56 examples or more are compared");
}

using GradientValues = std::map<std::string, std::vector<float>>;

GradientValues ValuesOf(const std::map<std::string, Tensor>& gradients, const std::string& prefix = "") {
    GradientValues all;
    for (const auto& [name, tensor] : gradients) {
        const float* values = tensor.Data<float>();
        all[prefix + name] = {values, values + tensor.NumElements()};
    }
    return all;
}

// Each module's gradients by "layer3.weight"
GradientValues Gradients(IExecutableModel& model) {
    GradientValues all;
    for (size_t i = 0; i < model.LayerCount(); ++i)
        all.merge(ValuesOf(model.LayerModule(i)->GetGradients(), "layer" + std::to_string(i) + "."));
    return all;
}

double SumOf(const GradientValues& gradients, const std::string& prefix = "") {
    double sum = 0.0;
    for (const auto& [key, values] : gradients)
        if (key.rfind(prefix, 0) == 0)
            for (const float value : values) sum += std::abs(value);
    return sum;
}

// `released` holds zeros of the shapes `first` has, and `again` what `first` had
void CheckComeBack(const std::string& name, const GradientValues& first, const GradientValues& released,
                   const GradientValues& again) {
    std::string kept;
    for (const auto& [key, values] : first)
        if (!released.count(key) || released.at(key).size() != values.size() || SumOf(released, key) != 0.0) kept += " " + key;
    Check(kept.empty() && released.size() == first.size(), name + ": not zeros of the same shapes after a release:" + kept);
    double furthest = first.size() == again.size() ? 0.0 : 1.0;
    std::string where;
    for (const auto& [key, values] : first)
        for (size_t i = 0; again.count(key) && i < values.size(); ++i) {
            const double off = std::abs(double(values[i]) - again.at(key).at(i)) / (1.0 + std::abs(values[i]));
            if (off > furthest) furthest = off, where = key;
        }
    Check(furthest < 1e-5, name + ": the next pass gives other gradients: " + where + " off by " + std::to_string(furthest));
}

// The modules no family graph holds, and a decoder that reads a memory
void CheckModuleReleases() {
    const auto check = [](const std::string& name, Module& module, const std::vector<Tensor>& inputs) {
        const auto pass = [&] {
            const Tensor output = module.ForwardInputs(inputs);
            module.BackwardInputs(Tensor::RandomSeeded(output.Shape(), 6));
            return ValuesOf(module.GetGradients());
        };
        const auto first = pass();
        Check(SumOf(first) > 0.0, name + ": no gradient");
        Check(ReleaseModuleGradients(module), name + ": cannot let its gradients go");
        const auto released = ValuesOf(module.GetGradients());
        CheckComeBack(name, first, released, pass());
    };
    const Tensor steps = Tensor::RandomSeeded({3, 12, 8}, 5), memory = Tensor::RandomSeeded({3, 6, 8}, 7);
    GRUModule gru(8, 5, 2, true);
    check("a GRU both ways", gru, {steps});
    RNNModule rnn(8, 5, 2, false, "tanh", true);
    check("an RNN both ways", rnn, {steps});
    Conv3DModule volume(4, 4, 4, 2, 3, 3);
    check("a volume convolution", volume, {Tensor::RandomSeeded({3, 2 * 4 * 4 * 4}, 5)});
    TimeDistributedDenseModule each_step(8, 6);
    check("a Dense at each step", each_step, {steps});
    CrossAttentionModule cross(8, 2);
    check("cross attention", cross, {steps, memory, memory});
    EmbeddingModule table(20, 8);
    TiedOutputProjectionModule tied(table, true);
    check("a tied output with a bias", tied, {steps});
    std::vector<float> ids(3 * 12 * 2);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<float>(i * 7 % 10);
    SequenceFeatureFusionModule fusion(10, 4, 10, 3);
    check("words and their kinds", fusion, {Tensor({3, 12, 2}, ids.data(), DataType::Float32)});

    TransformerDecoderLayer decoder(8, 2, 16, 0.0f);
    const auto gradients = [&] {
        auto all = decoder.GetParameters();
        std::erase_if(all, [](const auto& entry) {
            const auto dot = entry.first.rfind('.');
            return entry.first.compare(dot == std::string::npos ? 0 : dot + 1, 5, "grad_") != 0;
        });
        return ValuesOf(all);
    };
    const auto pass = [&] {
        const Tensor output = decoder.Forward(steps, memory);
        decoder.Backward(Tensor::RandomSeeded(output.Shape(), 6));
        return gradients();
    };
    const auto first = pass();
    Check(SumOf(first, "cross_attn.") > 0.0 && SumOf(first, "norm3.") > 0.0, "a decoder with a memory: no gradient");
    decoder.ReleaseGradients();
    const auto released = gradients();
    CheckComeBack("a decoder with a memory", first, released, pass());
}

// A training step runs backward through the modules in `expected` alone, and
// they get the gradients of a whole pass.
void CheckStopsEarly(const std::string& name, IExecutableModel& model, const Tensor& input, const std::set<size_t>& expected) {
    std::set<size_t> ran;
    const auto pass = [&] {
        SeedCurrentArrayFireRandomEngine(11);
        const Tensor output = model.Forward(input);
        ran.clear();
        BackendDebugHooks::SetDebugEventCallback([&](const std::string& stage, const std::string& message) {
            if (stage == "ModelBackward") ran.insert(std::stoul(message.substr(message.find('=') + 1)));
        });
        model.Backward(Tensor::RandomSeeded(output.Shape(), 6));
        BackendDebugHooks::SetDebugEventCallback({});
        return ValuesOf(model.GetGradients());
    };
    const auto whole = pass();
    Check(ran.size() == model.LayerCount(), name + ": a whole pass runs every layer");
    GradientValues step;
    {
        const InputGradientUnwanted weights_only(model);
        step = pass();
    }
    std::string layers;
    for (const size_t layer : ran) layers += " " + std::to_string(layer);
    Check(ran == expected, name + ": a step whose first layers are frozen ran backward through" + layers);
    double furthest = whole.size() == step.size() ? 0.0 : 1.0;
    for (const auto& [key, values] : whole)
        for (size_t i = 0; step.count(key) && i < values.size(); ++i)
            furthest = (std::max)(furthest, std::abs(double(values[i]) - step.at(key).at(i)) / (1.0 + std::abs(values[i])));
    Check(furthest < 1e-5, name + ": a step that ends early gives other gradients, off by " + std::to_string(furthest));
}

// Two branches from one frozen layer: the step reaches the one that trains
void CheckBranchStops() {
    using test::cross_attention_graph::Pin;
    test::paired_graph::Graph g;
    gui::MLNode data;
    data.id = g.next_node++;
    data.type = T::DataInput;
    data.name = "Data";
    data.outputs = {Pin(9001, gui::PinType::Tensor, "Data", false), Pin(9002, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "rows"}, {"shape", "[8]"}};
    g.nodes.push_back(data);
    const auto dense = [&](const char* name, const char* units) { return g.Add(T::Dense, name, {{"units", units}}); };
    const int first = dense("First", "8"), still = dense("Still", "6"), learns = dense("Learns", "6"), head = dense("Head", "2");
    const int sum = g.Add(T::Add, "Sum"), loss = g.Add(T::MSELoss, "MSE");
    g.Link(data.id, first);
    g.Link(first, still);
    g.Link(first, learns);
    g.LinkPins(still, g.Node(still).outputs.at(0).id, sum, g.Node(sum).inputs.at(0).id);
    g.LinkPins(learns, g.Node(learns).outputs.at(0).id, sum, g.Node(sum).inputs.at(1).id);
    g.Link(sum, head);
    g.Link(head, loss);
    g.LinkPins(data.id, 9002, loss, g.Node(loss).inputs.at(1).id);
    g.Link(loss, g.Add(T::SGD, "SGD"));
    auto built = BuildExecutableFromConfig(Compile(g.nodes, g.links));
    Check(built.ok(), "the branched graph builds: " + built.error_message);
    if (!built.ok()) return;
    std::set<size_t> expected;
    for (const auto& entry : built.module_provenance) {
        if (!entry.created()) continue;
        const bool frozen = entry.node_name == "First" || entry.node_name == "Still";
        built.model->LayerModule(*entry.module_index)->SetTrainable(!frozen);
        if (!frozen) expected.insert(*entry.module_index);
    }
    Check(expected.size() == 2 && built.model->LayerCount() == 4, "two of four layers train");
    CheckStopsEarly("two branches", *built.model, Tensor::RandomSeeded({3, 8}, 5), expected);
}

// Every layer's gradients can go and come back: zeros of the same shape after
// a release, and the same values from the next backward pass. A frozen layer's
// are gone when the pass is over.
void CheckReleases(const std::string& name, const TrainingConfiguration& config) {
    auto built = BuildExecutableFromConfig(config);
    if (!built.ok()) return;  // CheckAgrees says so
    IExecutableModel& model = *built.model;
    std::vector<size_t> shape{3};
    shape.insert(shape.end(), config.input_shape.begin(), config.input_shape.end());
    // Images run with the batch last
    if (config.input_shape.size() == 3) std::rotate(shape.begin(), shape.begin() + 1, shape.end());
    Tensor input = Tensor::RandomSeeded(shape, 5);
    if (config.layers.front().type == T::Embedding) {
        std::vector<int32_t> ids(Count(shape));
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i * 7 % 20);
        input = Tensor(shape, ids.data(), DataType::Int32);
    }
    model.SetTraining(true);
    const auto pass = [&] {
        SeedCurrentArrayFireRandomEngine(11);  // the same dropout each time
        const Tensor output = model.Forward(input);
        model.Backward(Tensor::RandomSeeded(output.Shape(), 6));
        return Gradients(model);
    };
    const auto first = pass();
    size_t with_values = 0;
    for (size_t i = 0; i < model.LayerCount(); ++i) {
        Module& module = *model.LayerModule(i);
        const std::string own = "layer" + std::to_string(i) + ".";
        const double sum = SumOf(first, own);
        if (module.HasParameters() && !module.IsTrainable()) {
            Check(sum == 0.0, name + ": " + module.GetName() + " is frozen and keeps gradients");
        } else if (module.HasParameters()) {
            with_values += sum > 0.0;
            Check(ReleaseModuleGradients(module), name + ": " + module.GetName() + " cannot let its gradients go");
        }
    }
    Check(with_values > 0, name + ": no layer had a gradient");
    const auto released = Gradients(model);
    CheckComeBack(name, first, released, pass());

    // The first half frozen, as in fine-tuning
    std::vector<size_t> weights;
    for (size_t i = 0; i < model.LayerCount(); ++i)
        if (Trains(*model.LayerModule(i))) weights.push_back(i);
    for (size_t i = 0; i < weights.size() / 2; ++i) model.LayerModule(weights[i])->SetTrainable(false);
    std::set<size_t> expected;
    for (size_t i = weights[weights.size() / 2]; i < model.LayerCount(); ++i) expected.insert(i);
    CheckStopsEarly(name, model, input, expected);
}

void CheckFamilies() {
    for (const auto& [name, config] : LayerFamilies()) {
        CheckAgrees(name, config);
        CheckReleases(name, config);
    }
    CheckModuleReleases();
    CheckBranchStops();
    auto rows = Chain("[16]", {{T::LSTM, {{"hidden_size", "5"}, {"return_sequences", "false"}}}, {T::Dense, {{"units", "2"}}}});
    rows.sequence_input_shape = {8, 2};
    CheckAgrees("an LSTM on rows of 8 steps", rows);
    const auto cross = test::cross_attention_graph::CrossAttentionGraph({6, 8}, {2, 2}, 8, 2, 3, true);
    CheckAgrees("cross attention", Compile(cross.nodes, cross.links));
    CheckAgrees("a model made in code", test::PreferenceModelConfig());

    Example tied = Load("cyx_transformer_enwik8/plain_decoder_3.cyxgraph");
    const auto untied_estimate = EstimateTrainingMemory(Compile(tied.nodes, tied.links));
    tied.Node("Character logits 256").parameters["tie_embedding"] = "true";
    const auto tied_config = Compile(tied.nodes, tied.links);
    CheckAgrees("a tied output projection", tied_config);
    CheckReleases("a tied output projection", tied_config);
    const auto tied_estimate = EstimateTrainingMemory(tied_config);
    Check(untied_estimate.trained_elements - tied_estimate.trained_elements == 256 * 192 + 256 &&
              tied_estimate.backward_bytes == untied_estimate.backward_bytes + 256 * 192 * 4,
          "a tied table is held once, and its second gradient during the backward pass");

    auto wrong_table = tied_config;
    for (auto& layer : wrong_table.layers)
        if (layer.name == "Character logits 256") layer.units = 255;
    Check(!EstimateTrainingMemory(wrong_table).available, "a projection that does not fit the table it shares has no estimate");

    tied.Node("Next-character cross entropy").type = T::PreferencePairLoss;
    const auto preference = EstimateTrainingMemory(Compile(tied.nodes, tied.links));
    Check(preference.available && !preference.not_counted.empty() &&
              preference.not_counted.front().find("reference model") != std::string::npos,
          "a Preference Loss's second model is named, not counted");
}

// What the step's settings add, on two Dense layers of 1000 x 1000.
void CheckStepSettings() {
    auto config = Chain("[1000]", {{T::Dense, {{"units", "1000"}}}, {T::Dense, {{"units", "1000"}}}});
    config.batch_size = 2;
    config.momentum = 0.0f;
    const uint64_t weights = 2 * (1000 * 1000 + 1000) * 4;
    const bool cpu = af::getActiveBackend() == AF_BACKEND_CPU;
    const auto plain = EstimateTrainingMemory(config);
    Check(plain.parameter_bytes == weights && plain.optimizer_bytes == 0 &&
              plain.optimizer_step_bytes == (cpu ? weights : weights / 2),
          "SGD: new weights beside the old while the device is not waited for");
    Check(plain.backward_bytes == 1000 * 1000 * 4 + (1000 + 1000) * 2 * 4, "the backward pass: one gradient tensor and two layers'");
    Check(plain.total_bytes == plain.parameter_bytes + plain.gradient_bytes + plain.activation_bytes +
                                   (std::max)(plain.backward_bytes, plain.optimizer_step_bytes) &&
              plain.PeaksInOptimizerStep() == cpu,
          "the total is what is held and the larger moment");

    auto changed = config;
    changed.optimizer_type = T::Adam;
    const auto adam = EstimateTrainingMemory(changed);
    auto reduced = config;
    reduced.optimizer_type = T::Adafactor;
    Check(EstimateTrainingMemory(reduced).optimizer_bytes == 2 * (1000 + 1000 + 1000) * 4,
          "Adafactor row and column factors plus one bias accumulator per layer");
    cyxwiz::ModelLayers invalid;
    std::string problem;
    if (cyxwiz::ReadModelLayers(reduced, invalid, problem) && !invalid.state.empty()) {
        invalid.state.front().shape = std::vector<size_t>{static_cast<size_t>(-1), 2};
        Check(!EstimateTrainingMemory(reduced, invalid).available, "oversized state shape cannot wrap to a small estimate");
    } else {
        Check(false, "inspect the optimizer memory fixture: " + problem);
    }
    reduced.optimizer_type = T::Muon;
    Check(EstimateTrainingMemory(reduced).optimizer_bytes == 2 * (1000 * 1000 + 2 * 1000) * 4,
          "Muon has one buffer per matrix and two for the AdamW bias update");
    // Together where the device's provider takes it (every weight at once), else
    // layer by layer: a GPU then holds a layer's new bias, and three tensors
    // of its weight
    const bool together = NeuralProviderRegistry::Instance().FindSupporting(
                              JointAdamRequest(changed, CaptureCurrentNeuralDeviceTarget(), 4)) != nullptr;
    std::printf("  Adam steps %s\n", together ? "every weight together" : "layer by layer");
    Check(adam.optimizer_bytes == 2 * weights &&
              adam.optimizer_step_bytes == (cpu || together ? 3 * weights : 1000 * 4 + 3 * 1000 * 1000 * 4),
          "Adam: three tensors a weight");
    changed.grad_accum_steps = 4;
    const auto accumulated = EstimateTrainingMemory(changed);
    Check(accumulated.optimizer_step_bytes == adam.optimizer_step_bytes + 2 * weights &&
              accumulated.backward_bytes == adam.backward_bytes + weights,
          "accumulation: 8 bytes a weight in the step, 4 in the backward pass");
    changed.regularization_l2 = 0.01f;
    Check(EstimateTrainingMemory(changed).optimizer_step_bytes == accumulated.optimizer_step_bytes,
          "a penalty on averaged gradients replaces them");
    changed.grad_accum_steps = 1;
    Check(EstimateTrainingMemory(changed).optimizer_step_bytes == adam.optimizer_step_bytes + weights,
          "a penalty: 4 bytes a weight");

    constexpr uint64_t kSmall = 1448 * 1448 * 4, kLarge = 4096 * 4096 * 4;
    std::map<std::string, uint64_t> small, large;
    for (int i = 0; i < 40; ++i) small["layer" + std::to_string(i) + ".weight"] = kSmall;
    for (int i = 0; i < 5; ++i) large["layer" + std::to_string(i) + ".weight"] = kLarge;
    // As test_lean_optimizer_step.cpp measures them: 215.97 and 64 MiB
    Check(LayerByLayerStepBytes(small, 2, true, true) == 9 * 3 * kSmall, "small tensors: three each until 64 MiB are stepped");
    Check(LayerByLayerStepBytes(large, 2, true, true) == kLarge, "a large tensor: one of its three at a time");
    Check(LayerByLayerStepBytes(large, 2, false, true) == 3 * kLarge, "an optimizer that does not take turns: all three");
    Check(LayerByLayerStepBytes(small, 2, true, false) == 3 * kSmall && LayerByLayerStepBytes(large, 2, true, false) == kLarge,
          "a device that gives old values back at once: the largest layer's new ones");
    Check(LayerByLayerStepBytes({{"layer0.a", 100}, {"layer0.b", 10}, {"layer1.a", 50}}, 2, true, false) == 300 &&
              LayerByLayerStepBytes({{"layer0.a", 100}, {"layer0.b", 90}}, 2, true, false) == 100 + 3 * 90,
          "a layer's new weights wait for its last tensor");
}

void CheckLargeModel() {
    std::vector<std::pair<T, std::map<std::string, std::string>>> dense(10, {T::Dense, {{"units", "8192"}}});
    auto config = Chain("[8192]", dense);
    config.batch_size = 256;
    config.optimizer_type = T::Adam;
    af::deviceGC();
    const DeviceBytes before = HeldBytes();
    InUseWatch watch;
    const auto estimate = EstimateTrainingMemory(config);
    const double during = (static_cast<double>(watch.Stop()) - static_cast<double>(before.in_use)) / kMiB;
    const double rise = (static_cast<double>(HeldBytes().total) - static_cast<double>(before.total)) / kMiB;
    std::printf("  ten 8192 x 8192 Dense layers: estimate %.0f MiB, %.0f of weights; the device held %.1f MiB more at most, %.1f after\n",
                estimate.total_bytes / kMiB, estimate.parameter_bytes / kMiB, during, rise);
    Check(estimate.available && during < 1.0 && rise < 1.0, "no Dense layer is made to estimate it");
    // Measured on a graphics card with these settings: 10,593 MiB
    Check(estimate.total_bytes > 10593 * 0.98 * kMiB && estimate.total_bytes < 10593 * 1.02 * kMiB,
          "within 2% of the measured step");

    // Layers that must be made, one at a time: 6 x 50 MiB
    std::vector<std::pair<T, std::map<std::string, std::string>>> encoders(
        6, {T::TransformerEncoder, {{"d_model", "1024"}, {"num_heads", "8"}, {"dim_feedforward", "4096"}}});
    encoders.push_back({T::Dense, {{"units", "2"}}});
    config = Chain("[4, 1024]", encoders);
    af::deviceGC();
    const size_t start = HeldBytes().total;
    size_t most = 0;
    std::string error;
    const std::vector<bool> build_all(config.layers.size(), false);
    Check(VisitModelLayers(config, build_all,
                           [&](SequentialModel&, const std::vector<BuiltModuleProvenance>&) {
                               most = (std::max)(most, HeldBytes().total - start);
                           },
                           error),
          "the encoders are read: " + error);
    const auto encoder_bytes = EstimateTrainingMemory(config).parameter_bytes;
    std::printf("  six encoders of %.0f MiB together: the device held %.0f MiB at most\n", encoder_bytes / kMiB, most / kMiB);
    Check(encoder_bytes > 250 * kMiB && most > 0 && most < encoder_bytes / 2, "one encoder at a time is on the device");
}

struct Measured {
    uint64_t total = 0;   // ArrayFire's, after the step: at least the peak
    uint64_t in_use = 0;  // the most seen during the step: at most the peak
};

// Real steps (MSE): forward, loss, backward, optimizer.
Measured MeasureSteps(const TrainingConfiguration& config) {
    af::sync();
    af::deviceGC();
    const DeviceBytes before = HeldBytes();
    Measured most;
    {
        auto built = BuildExecutableFromConfig(config);
        if (!built.ok()) throw std::runtime_error(built.error_message);
        built.model->SetTraining(true);
        std::vector<size_t> shape{static_cast<size_t>(config.batch_size)};
        shape.insert(shape.end(), config.input_shape.begin(), config.input_shape.end());
        // Images run with the batch last
        if (config.input_shape.size() == 3) std::rotate(shape.begin(), shape.begin() + 1, shape.end());
        AdamRoute route;
        OptimizerStepSettings settings;
        settings.regularization_l1 = config.regularization_l1;
        settings.regularization_l2 = config.regularization_l2;
        settings.joint_adam = &route;
        // The first step makes the moments. Each step after the second has the
        // same peak; a busy machine can keep the watch from seeing it in one, so
        // there are more until it has read often enough.
        size_t readings = 0;
        for (int step = 0; step < 5 || (readings < 300 && step < 100); ++step) {
            if (step == 2) {
                af::sync();
                af::deviceGC();
            }
            std::optional<InUseWatch> watch;
            if (step >= 2) watch.emplace();
            Tensor batch = Tensor::Zeros(shape);
            const Tensor output = built.model->Forward(batch);
            const Tensor target = Tensor::Ones(output.Shape());
            built.loss->Forward(output, target);
            built.model->Backward(built.loss->Backward(output, target));
            auto gradients = built.model->GetGradients();
            ApplyOptimizerStep(*built.model, *built.optimizer, gradients, settings);
            af::sync();
            if (watch) {
                const size_t seen = watch->Stop();
                readings += watch->Readings();
                if (seen > before.in_use) most.in_use = (std::max)(most.in_use, static_cast<uint64_t>(seen - before.in_use));
            }
            if (step == 2) most.total = HeldBytes().total - before.total;
        }
    }
    return most;
}

void CheckMeasured() {
    using Layer = std::pair<T, std::map<std::string, std::string>>;
    using Layers = std::vector<Layer>;
    using Settings = std::map<std::string, std::string>;
    struct Case {
        std::string name;
        TrainingConfiguration config;
        int batch;
        double at_least = 0.9, at_most = 1.1;  // of the peak, on the CPU without its queue
        size_t not_counted = 0;
    };
    std::vector<Case> cases;
    const Layer relu{T::ReLU, {}}, flatten{T::Flatten, {}}, head{T::Dense, {{"units", "2"}}};
    const auto conv = [](const char* filters) {
        return Layer{T::Conv2D, {{"filters", filters}, {"kernel_size", "3"}, {"padding", "1"}}};
    };
    const Layers dense(6, {T::Dense, {{"units", "2048"}}});
    cases.push_back({"Dense stack", Chain("[2048]", dense), 64, 0.97, 1.05});
    cases.push_back({"Dense stack, SGD", cases[0].config, 64, 0.97, 1.05});
    cases.back().config.optimizer_type = T::SGD;
    cases.push_back({"Dense stack, L2", cases[0].config, 64, 0.97, 1.05});
    cases.back().config.regularization_l2 = 0.01f;
    cases.push_back({"Dense stack, batch 2048", cases[0].config, 2048, 0.9, 1.05});
    cases.push_back({"convolutions",
                     Chain("[32, 32, 8]", {conv("32"), relu, conv("32"), relu, conv("32"), relu, flatten, head}), 32, 0.9, 1.05});

    // Batch first: the layers after it read its steps
    const Layer last_step{T::LSTM, {{"hidden_size", "4"}, {"return_sequences", "false"}}};
    const auto conv1d = [](const char* filters) {
        return Layer{T::Conv1D, {{"filters", filters}, {"kernel_size", "3"}, {"padding", "1"}}};
    };
    cases.push_back({"Conv1D into an LSTM, 1 channel", Chain("[1024]", {conv1d("64"), last_step, head}), 32});
    cases.push_back({"Conv1D x 2 into an LSTM", Chain("[512]", {conv1d("32"), relu, conv1d("64"), last_step, head}), 32});

    // A layer on [steps, width] sequences, twice: the second time the steps,
    // the width and the batch all differ, each by another factor.
    struct Sequences {
        int steps, width, batch;
    };
    const auto twice = [&](const std::string& name, T type, const Settings& settings, Sequences one, Sequences other) {
        for (const Sequences& s : {one, other}) {
            const std::string width = std::to_string(s.width);
            Settings all = settings;
            const bool recurrent = type == T::LSTM || type == T::GRU || type == T::RNN;
            const bool block = type == T::TransformerEncoder || type == T::TransformerDecoder || type == T::CyxTransformerDecoder;
            if (!recurrent) all[block ? "d_model" : "embed_dim"] = width;
            Layers layers{{type, all}};
            if (!recurrent || all["return_sequences"] == "true") layers.push_back(flatten);
            layers.push_back(head);
            cases.push_back({name + " [" + std::to_string(s.steps) + ", " + width + "] x " + std::to_string(s.batch),
                             Chain("[" + std::to_string(s.steps) + ", " + width + "]", layers), s.batch});
        }
    };
    const auto recurrent = [](const char* hidden, const char* levels, const char* both, const char* sequences, const char* dropout) {
        return Settings{{"hidden_size", hidden}, {"num_layers", levels}, {"bidirectional", both},
                        {"return_sequences", sequences}, {"dropout", dropout}};
    };
    const Sequences long_rows{40, 32, 64}, wide_rows{16, 256, 96};
    twice("LSTM", T::LSTM, recurrent("128", "1", "false", "true", "0"), long_rows, wide_rows);
    twice("LSTM, 2 levels", T::LSTM, recurrent("128", "2", "false", "false", "0.2"), long_rows, wide_rows);
    twice("LSTM, 3 levels", T::LSTM, recurrent("128", "3", "false", "false", "0"), long_rows, wide_rows);
    twice("LSTM, 2 levels both ways", T::LSTM, recurrent("64", "2", "true", "true", "0.2"), long_rows, wide_rows);
    twice("GRU", T::GRU, recurrent("128", "1", "false", "true", "0"), long_rows, wide_rows);
    twice("GRU, 2 levels both ways", T::GRU, recurrent("64", "2", "true", "false", "0"), long_rows, wide_rows);
    twice("RNN", T::RNN, recurrent("256", "1", "false", "true", "0"), long_rows, wide_rows);
    twice("RNN, 3 levels", T::RNN, recurrent("256", "3", "false", "false", "0"), long_rows, wide_rows);
    twice("RNN, 2 levels both ways", T::RNN, recurrent("128", "2", "true", "true", "0"), long_rows, wide_rows);

    // The [heads, steps, steps] weights are most of the first, little of the second
    const Sequences many_steps{64, 64, 32}, few_steps{24, 192, 48};
    twice("attention", T::MultiHeadAttention, {{"num_heads", "4"}}, many_steps, few_steps);
    twice("attention, dropout", T::MultiHeadAttention, {{"num_heads", "8"}, {"dropout", "0.1"}}, many_steps, few_steps);
    twice("linear attention", T::LinearAttention, {{"num_heads", "4"}}, many_steps, few_steps);
    twice("linear attention, causal", T::LinearAttention, {{"num_heads", "8"}, {"causal", "true"}}, many_steps, few_steps);
    // The order in which the terms of the input's gradient are made is the
    // compiler's: GCC's holds one [batch, steps, width] less than the estimate's
    for (size_t i = cases.size() - 4; i < cases.size(); ++i) cases[i].at_most = 1.12;
    const Settings block{{"num_heads", "4"}, {"dim_feedforward", "384"}};
    const auto with = [&](Settings more) {
        more.insert(block.begin(), block.end());
        return more;
    };
    twice("encoder", T::TransformerEncoder, with({{"dropout", "0.1"}, {"norm_first", "false"}}), many_steps, few_steps);
    twice("encoder, norm first", T::TransformerEncoder, with({{"dropout", "0"}, {"norm_first", "true"}}), many_steps, few_steps);
    twice("decoder", T::TransformerDecoder, with({{"dropout", "0"}, {"norm_first", "false"}}), many_steps, few_steps);
    twice("decoder, gated", T::CyxTransformerDecoder,
          with({{"dropout", "0"}, {"norm_first", "true"}, {"norm_type", "rms_norm"}, {"ffn_type", "gated"}, {"num_kv_heads", "2"},
                {"qk_norm", "true"}}),
          many_steps, few_steps);
    twice("decoder, 3 passes", T::CyxTransformerDecoder, with({{"dropout", "0.1"}, {"norm_first", "true"}, {"repeat", "3"}}),
          many_steps, few_steps);
    twice("decoder, 3 passes, norm last", T::CyxTransformerDecoder,
          with({{"dropout", "0"}, {"norm_first", "false"}, {"repeat", "3"}}), many_steps, few_steps);
    twice("decoder, 3 passes, step embedding", T::CyxTransformerDecoder,
          with({{"dropout", "0"}, {"norm_first", "true"}, {"repeat", "3"}, {"step_signal", "step_embedding"}}),
          many_steps, few_steps);
    twice("decoder, 2 passes, input injected", T::CyxTransformerDecoder,
          with({{"dropout", "0"}, {"norm_first", "true"}, {"repeat", "2"}, {"step_signal", "input_injection"}}),
          many_steps, few_steps);
    twice("decoder, parallel", T::CyxTransformerDecoder,
          with({{"dropout", "0"}, {"norm_first", "true"}, {"block_layout", "parallel"}}), many_steps, few_steps);
    twice("decoder, sandwich", T::CyxTransformerDecoder,
          with({{"dropout", "0"}, {"norm_first", "true"}, {"sandwich_norm", "true"}}), many_steps, few_steps);
    // Its weights are most of it: the gradients of each pass
    const Layer wide{T::CyxTransformerDecoder,
                     {{"num_heads", "4"}, {"dim_feedforward", "2048"}, {"dropout", "0"}, {"norm_first", "true"}, {"repeat", "4"}}};
    cases.push_back({"decoder, 4 passes, wide", Chain("[8, 512]", {wide, flatten, head}), 4});
    // Two of a kind: the second holds the last step's values while the first runs
    const Layer encoder{T::TransformerEncoder, {{"d_model", "128"}, {"num_heads", "4"}, {"dim_feedforward", "512"}}};
    cases.push_back({"two encoders", Chain("[128, 128]", {encoder, encoder, flatten, head}), 32});
    cases.push_back({"two LSTMs", Chain("[32, 64]", {{T::LSTM, recurrent("256", "1", "false", "true", "0")},
                                                     {T::LSTM, recurrent("256", "1", "false", "false", "0")}, head}), 64});
    const auto cross = [&](int queries, int keys, int width, int batch) {
        const auto graph = test::cross_attention_graph::CrossAttentionGraph(
            {static_cast<size_t>(queries + keys), static_cast<size_t>(width)}, {queries}, width, 4, 2, false);
        cases.push_back({"cross attention, " + std::to_string(queries) + " queries, " + std::to_string(keys) + " keys, " +
                             std::to_string(width),
                         Compile(graph.nodes, graph.links), batch});
    };
    // The graph runtime's gradients of every pin are counted beside the working
    // set, and the attention's forward pass, its larger one, has none of them
    for (const Sequences& s : {many_steps, few_steps}) {
        cross(s.steps, s.steps, s.width, s.batch);
        cases.back().at_most = 1.15;
    }
    cross(48, 96, 64, 32);  // counted with 48 keys: named, and not held against the peak
    cases.back().at_least = 0.0;
    cases.back().not_counted = 1;

    const bool cpu = af::getActiveBackend() == AF_BACKEND_CPU;
    std::printf("  %-46s %8s %8s %8s %8s %8s %8s %8s %8s\n", "MiB", "held", "passes", "step", "estimate", "in use",
                "total", "/in use", "/total");
    for (Case& c : cases) {
        auto& config = c.config;
        config.batch_size = c.batch;
        if (c.name != "Dense stack, SGD") config.optimizer_type = T::Adam;
        config.learning_rate = 0.001f;
        ModelLayers layers;
        std::string error;
        Check(ReadModelLayers(config, layers, error), c.name + ": " + error);
        const auto estimate = EstimateTrainingMemory(config, layers);
        const Measured measured = MeasureSteps(config);
        const uint64_t held = estimate.total_bytes - (std::max)(estimate.backward_bytes, estimate.optimizer_step_bytes);
        uint64_t step = estimate.optimizer_step_bytes;
        if (cpu && !cpu_queue) {  // the estimate is for the queue a run has
            std::map<std::string, uint64_t> trained;
            for (const auto& tensor : layers.state) trained[tensor.name] = Count(*tensor.shape) * 4;
            const bool adam = config.optimizer_type == T::Adam;
            const size_t kept = estimate.optimizer_tensors_per_parameter;
            step += LayerByLayerStepBytes(trained, kept, adam, false);
            step -= LayerByLayerStepBytes(trained, kept, adam, true);
        }
        const double total = static_cast<double>(held + (std::max)(estimate.backward_bytes, step));
        const double ratio = total / static_cast<double>(measured.in_use);
        std::printf("  %-46s %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.2f %8.2f\n", c.name.c_str(), held / kMiB,
                    estimate.backward_bytes / kMiB, step / kMiB, total / kMiB, measured.in_use / kMiB,
                    measured.total / kMiB, ratio, total / static_cast<double>(measured.total));
        // A layer a provider runs works in buffers of the provider's own,
        // which ArrayFire does not count
        const bool provider = RunsOnProvider(config);
        if (provider) std::printf("  (a layer ran on the device's provider: not compared)\n");
        else if (!cpu && c.at_least > 0.0)
            Check(ratio > 0.6 && ratio < 1.6, c.name + ": the estimate is " + std::to_string(ratio) + " of the peak");
        if (cpu && !cpu_queue && c.at_least > 0.0)
            Check(ratio > c.at_least && ratio < c.at_most, c.name + ": the estimate is " + std::to_string(ratio) + " of the peak");
        Check(estimate.available && (provider || estimate.not_counted.size() == c.not_counted),
              c.name + ": what is not counted is named, and nothing else");
    }
}

// Claims every recurrent, attention and convolution request of the CPU, and runs none.
class ProviderStub final : public INeuralNetworkProvider {
public:
    const char* ProviderId() const override { return "cyxwiz.test-memory"; }
    DeviceType Platform() const override { return DeviceType::CPU; }
    std::string Version() const override { return "test"; }
    NeuralCapability QueryCapability(const NeuralOpRequest&) const override {
        NeuralCapability capability;
        capability.supported = true;
        return capability;
    }
    NeuralResourceEstimate EstimateResources(const NeuralOpRequest& request) const override {
        NeuralResourceEstimate estimate;
        if (request.op == NeuralOp::LstmForward) estimate.workspace_bytes = 1000;
        if (request.op == NeuralOp::LstmBackward) estimate.workspace_bytes = 5000;
        if (request.op == NeuralOp::Conv2dForward) estimate.workspace_bytes = 2000;
        if (request.op == NeuralOp::Conv2dBackward) estimate.workspace_bytes = 7000;
        return estimate;
    }
    NeuralOpStatus Execute(const NeuralOpRequest&, NeuralOpBuffers&) override { return {}; }
};

// A layer the device's provider runs keeps no ArrayFire caches. The stub is the
// CPU's; a GPU may have a provider of its own.
void CheckProviderLayers() {
    if (CaptureCurrentNeuralDeviceTarget().platform != DeviceType::CPU) {
        std::printf("  (checked on the CPU only)\n");
        return;
    }
    using Layer = std::pair<T, std::map<std::string, std::string>>;
    const auto both = [](const TrainingConfiguration& config) {
        const auto arrayfire = EstimateTrainingMemory(config);
        NeuralProviderRegistry::Instance().Register(std::make_shared<ProviderStub>());
        const auto provider = EstimateTrainingMemory(config);
        NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-memory");
        return std::pair{arrayfire, provider};
    };
    const Layer lstm{T::LSTM, {{"hidden_size", "16"}, {"return_sequences", "false"}}}, head{T::Dense, {{"units", "2"}}};
    auto config = Chain("[32, 8]", {lstm, head});
    config.batch_size = 4;
    const auto [lstm_arrayfire, lstm_provider] = both(config);
    // Its output's and input's, and the largest tensor's
    const uint64_t gradients = (16 + 32 * 8) * 4 * 4 + 64 * 16 * 4;
    Check(lstm_provider.activation_elements_per_sample == lstm_provider.output_elements_per_sample &&
              lstm_arrayfire.activation_elements_per_sample > lstm_arrayfire.output_elements_per_sample &&
              lstm_provider.backward_bytes == gradients + 5000 && lstm_provider.not_counted.empty(),
          "an LSTM on a provider: no caches, and the larger pass's buffers as the provider says");

    config = Chain("[32, 8]", {{T::LSTM, {{"hidden_size", "16"}, {"return_sequences", "false"}, {"bidirectional", "true"}}}, head});
    const auto both_ways = both(config).second;
    Check(both_ways.not_counted.size() == 1 && both_ways.not_counted[0].find("two directions") != std::string::npos,
          "a bidirectional LSTM on a provider: what it keeps around the provider's two passes is named");

    config = Chain("[64, 8]", {{T::MultiHeadAttention, {{"embed_dim", "8"}, {"num_heads", "2"}}}, {T::Flatten, {}}, head});
    const auto [arrayfire, provider] = both(config);
    const uint64_t weights = 2 * 64 * 64;
    Check(arrayfire.activation_elements_per_sample - provider.activation_elements_per_sample == weights - 2 * 64 &&
              arrayfire.not_counted.empty() && provider.not_counted.size() == 1 &&
              provider.not_counted[0].find("provider") != std::string::npos,
          "attention on a provider: no [heads, steps, steps] weights, and what the provider holds is named");

    config = Chain("[8, 8, 3]", {{T::Conv2D, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "1"}}}, {T::Flatten, {}}, head});
    config.batch_size = 4;
    const auto [conv_arrayfire, conv_provider] = both(config);
    // Its output's and input's gradient, and the column matrices; without them
    // the flattening layer's two are the most
    const uint64_t on_arrayfire = 8 * 8 * (4 + 3) + 2 * 3 * 3 * 3 * 8 * 8, on_provider = 2 * 8 * 8 * 4;
    const auto beside = [](const ModelMemoryEstimate& e) { return e.backward_bytes - e.backward_elements_per_sample * 4 * 4; };
    Check(conv_arrayfire.backward_elements_per_sample == on_arrayfire &&
              conv_provider.backward_elements_per_sample == on_provider &&
              beside(conv_provider) == beside(conv_arrayfire) + 7000 &&
              conv_provider.activation_elements_per_sample == conv_arrayfire.activation_elements_per_sample &&
              conv_provider.not_counted.empty(),
          "a convolution on a provider: the larger pass's buffers as the provider says, in place of its column matrices");
}

// A provider takes a convolution's batch in parts, so its buffers do not grow
// with the images past its bound; ArrayFire's column matrices do.
void CheckLargeImages() {
    using Layer = std::pair<T, std::map<std::string, std::string>>;
    auto config = Chain("[224, 224, 64]", {{T::Conv2D, {{"filters", "64"}, {"kernel_size", "3"}, {"padding", "1"}}},
                                           Layer{T::Flatten, {}}, Layer{T::Dense, {{"units", "1"}}}});
    config.batch_size = 32;
    const auto estimate = EstimateTrainingMemory(config);
    const uint64_t a_sample = estimate.backward_elements_per_sample, columns = 2ull * 3 * 3 * 64 * 224 * 224;
    const uint64_t beside = estimate.backward_bytes - a_sample * 32 * 4;  // the provider's, and the largest gradient
    const bool provider = RunsOnProvider(config);
    std::printf("  a 224 x 224 convolution of 32 images: its backward pass %.0f MiB, on %s\n",
                estimate.backward_bytes / kMiB, provider ? "the device's provider" : "ArrayFire");
    Check(provider ? a_sample < columns && beside < (300ull << 20) : a_sample >= columns,
          "a convolution's own buffers: within the provider's bound, or two column matrices on ArrayFire");
}

// A batch of recordings with noise to take out holds the noisy and the clean
// sound beside the features; what is made for a moment is named, not guessed.
void CheckSounds() {
    namespace noisy = test::noise_graph;
    noisy::InstallRecordings();
    auto config = noisy::Compile(noisy::NoiseRemovalGraph().g);
    const auto estimate = EstimateTrainingMemory(config);
    for (CompiledFieldPin& field : config.fields) field.sample_shape.clear();
    const auto features_only = EstimateTrainingMemory(config);
    Check(estimate.available && features_only.available, "a noise removal graph has an estimate: " +
                                                             estimate.unavailable_reason);
    Check(estimate.activation_elements_per_sample == features_only.activation_elements_per_sample + 2 * noisy::kSamples &&
              estimate.output_elements_per_sample == features_only.output_elements_per_sample,
          "the two sounds of each clip count beside the features");
    Check(std::any_of(estimate.not_counted.begin(), estimate.not_counted.end(),
                      [](const std::string& line) { return line.find("the spectra that Apply Mask") != std::string::npos; }),
          "what the mask and the losses make for a moment is said not to be in it");
}

}  // namespace

int main() {
    const char* const synchronous = std::getenv("AF_SYNCHRONOUS_CALLS");  // read by ArrayFire as it loads
    cpu_queue = !synchronous || std::string(synchronous) != "1";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    spdlog::set_level(spdlog::level::err);
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
    test::InstallUnloadedDatasetHooks();
    const auto run = [](const char* what, void (*check)()) {
        std::cout << what << std::endl;
        try {
            check();
        } catch (const std::exception& e) {
            Check(false, std::string(what) + ": " + e.what());
        }
    };
    run("step settings", CheckStepSettings);
    run("layers on a provider", CheckProviderLayers);
    run("large images", CheckLargeImages);
    run("a large model", CheckLargeModel);
    run("measured steps", CheckMeasured);
    run("every layer", CheckFamilies);
    run("examples", CheckExamples);
    run("sounds", CheckSounds);  // last: it tells the compiler of recordings under every name
    std::cout << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
