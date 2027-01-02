// The training-step memory estimate (model_memory_estimate.h): what it counts
// without building the model is what the built model has, for every example and
// layer type; its peak is held against real training steps on the test device;
// and looking at a model larger than the device leaves the device almost empty.
// A part of a model whose batch comes in pieces (ModelStage) is measured too:
// less where its activations are most of it, and where its weights are, little
// more than in one piece.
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
#include "../src/core/model_stage.h"
#include "../src/core/optimizer_step.h"
#include "../src/core/provider_placement.h"
#include "../../cyxwiz-backend/src/algorithms/providers/neural_attention_contract.h"
#include "../src/core/weight_start.h"

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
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

    uint64_t trained = 0, kept = 0, frozen = 0;
    const auto state = built.model->GetState();
    same("tensors", layers.state.size(), state.size());
    for (size_t i = 0; i < state.size(); ++i) {
        const uint64_t elements = Count(state[i].value.Shape());
        (state[i].role == ModelStateRole::Trainable ? trained : kept) += elements;
        if (state[i].role == ModelStateRole::Frozen) frozen += elements;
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
    same("gradient bytes", estimate.gradient_bytes, (trained + frozen) * 4);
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
        Check(differences.empty(), name + ": " + differences);
        ++compared;
    }
    std::cout << "  " << compared << " examples compared with their models, " << not_built << " not built, " << refused
              << " refused\n";
    Check(compared >= 57, "57 examples or more are compared");
}

void CheckFamilies() {
    for (const auto& [name, config] : LayerFamilies()) CheckAgrees(name, config);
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
void CheckMemoryBounds() {
    if constexpr (sizeof(size_t) < 8) return;
    TrainingConfiguration config;
    config.is_valid = true;
    config.optimizer_type = gui::NodeType::SGD;
    config.batch_size = 1;
    ModelLayers layers;
    layers.contract.emplace();
    const auto estimate = [&](std::vector<size_t> shape) {
        config.input_shape = std::move(shape);
        return EstimateTrainingMemory(config, layers);
    };
    const auto unavailable = [](const ModelMemoryEstimate& result) {
        return !result.available && !result.total_bytes &&
               result.unavailable_reason.find("out of range") != std::string::npos;
    };
    const size_t wide = uint64_t{1} << 32;
    const size_t large = uint64_t{1} << 61;
    const auto valid = estimate({large});
    Check(valid.available && valid.activation_bytes == (uint64_t{1} << 63), "large exact activation");
    Check(unavailable(estimate({wide, wide})), "element product overflow");
    Check(unavailable(estimate({large * 2})), "Float32 activation byte overflow");
    const auto empty = estimate({large, 8, 0});
    Check(empty.available && empty.activation_bytes == 0, "empty tensor even after a large dimension");
    config.batch_size = 2;
    Check(unavailable(estimate({large})), "batch activation byte overflow");
    config.batch_size = 1;
    config.layers.resize(1);
    config.layers.front().type = gui::NodeType::ReLU;
    layers.memory.emplace_back();
    auto& module = layers.memory.front();
    module.kept = (std::numeric_limits<uint64_t>::max)();
    Check(unavailable(estimate({1})), "cached activations plus input overflow");
    module.kept = 0;
    module.pass_gradients = large * 2;
    Check(unavailable(estimate({1})), "backward byte overflow");
    module.pass_gradients = 5;
    config.layers.resize(2);
    config.layers.back().type = gui::NodeType::ReLU;
    layers.memory.emplace_back();
    layers.memory.back().compiled_layer_index = 1;
    layers.memory.back().pass_gradients = 3;
    Check(estimate({1}).backward_bytes == 5 * sizeof(float), "serialized blocks reuse pass gradient space");

    // Exercise the module formulas before the training estimate combines them.
    const auto limit = (std::numeric_limits<size_t>::max)();
    const auto overflows = [](auto fn) {
        try {
            fn();
        } catch (const std::overflow_error&) {
            return true;
        }
        return false;
    };
    DropoutModule dropout(0.5f);
    Check(dropout.CachedElementsPerSample({limit, 2, 0}) == 0 &&
              overflows([&] { dropout.CachedElementsPerSample({limit, 2}); }), "dropout cache bounds");
    MultiHeadAttentionModule attention(4, 2);
    CrossAttentionModule plain(4, 2);
    // Two query steps, three key steps, four features. R=4 rows, S=12 scores.
    const auto rectangular = plain.MemoryPerSample(2, 3, false);
    const auto packed = plain.MemoryPerSample(2, 3, true);
    Check(rectangular.cached == 80 && rectangular.working == 84 &&
              packed.cached == 76 && packed.working == 52,
          "cross attention uses separate query and key extents on both routes");
    const auto reverse = plain.MemoryPerSample(3, 2, false);
    const auto cross_dropout = CrossAttentionModule(4, 2, 0.25f).MemoryPerSample(3, 2, false);
    Check(reverse.cached == 74 && reverse.working == 88 &&
              cross_dropout.cached == 86 && cross_dropout.working == reverse.working,
          "transposed cross attention and the rectangular dropout mask");
    Check(plain.CachedElementsPerSample({3, 4}) == plain.MemoryPerSample(3, 3, false).cached &&
              plain.BackwardWorkingElementsPerSample({3, 4}) == plain.MemoryPerSample(3, 3, false).working,
          "the one-input estimate retains its equal-length convention");
    const size_t long_axis = static_cast<size_t>(uint64_t{1} << 32);
    Check(overflows([&] { plain.MemoryPerSample(long_axis, long_axis, false); }) &&
              plain.MemoryPerSample(long_axis, long_axis, true).cached == 30 * long_axis &&
              overflows([&] { plain.MemoryPerSample(2, limit / 4 + 1, true); }),
          "only unfused attention forms the score product, and all routes guard key projections");
    Check(attention.CachedElementsPerSample({3, 4}) == 72 &&
              overflows([&] { attention.CachedElementsPerSample({limit / 4, 4}); }),
          "attention projection and score storage");
    MultiHeadAttentionModule dropped(4, 2, 0.1f);
    Check(dropped.CachedElementsPerSample({3, 4}) == 90 &&
              dropped.BackwardWorkingElementsPerSample({3, 4}) == 138,
          "attention counts one mask and releases the previous cache");
    TransformerBlockOptions options;
    options.repeat = 2;
    TransformerDecoderModule twice(8, 2, 16, 0.0f, true, 0.0f, options);
    options.repeat = 4;
    TransformerDecoderModule four(8, 2, 16, 0.0f, true, 0.0f, options);
    Check(twice.PassGradientElements() > 0 && twice.PassGradientElements() == four.PassGradientElements() &&
              four.CachedElementsPerSample({3, 8}) == 2 * twice.CachedElementsPerSample({3, 8}),
          "repeat multiplies saved activations but only one extra gradient block is live");
    Conv1DModule conv(1, 1, 1);
    Check(conv.BackwardWorkingElementsPerSample({3, 1}) == 6 &&
              overflows([&] { conv.BackwardWorkingElementsPerSample({limit, 1}); }),
          "Conv1D backward workspace bounds");
    SqueezeExcitationModule gate(2, 1);
    Check(gate.BackwardWorkingElementsPerSample({3, 4, 2}) == 72 &&
              gate.BackwardWorkingElementsPerSample({limit, 2, 0}) == 0 &&
              overflows([&] { gate.BackwardWorkingElementsPerSample({limit / 3 + 1, 1, 1}); }),
          "squeeze-excitation gradient bounds");
    LSTMModule recurrent(2, 2, 1, true);
    Check(recurrent.BackwardWorkingElementsPerSample({0, 2}) == 0, "empty bidirectional sequence");
    Check(overflows([&] { LayerByLayerStepBytes({{"layer0.weight", large * 4}}, 2, false, true); }),
          "optimizer state product must not wrap");
}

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
    // Each matrix's moments in the host's memory; a bias's stay on the device.
    // The step has a matrix's on the device: two, and three new ones.
    constexpr uint64_t kMatrix = 1000 * 1000 * 4, kBias = 1000 * 4;
    Check(adam.no_host_state.empty() && adam.host_state_bytes == 4 * kMatrix && adam.host_state_step_bytes == kBias + 5 * kMatrix,
          "Adam's state in the host's memory: the matrices' moments, and one's on the device in the step");
    Check(adam.DevicePeakBytes(false) == adam.total_bytes &&
              adam.DevicePeakBytes(true) == adam.parameter_bytes + adam.gradient_bytes + adam.activation_bytes + 4 * kBias +
                                                (std::max)(adam.backward_bytes, kBias + 5 * kMatrix) &&
              adam.HostPeakBytes() == 5 * kMatrix,
          "the device's peak without the matrices' moments, and the host's with them and a checkpoint's tensor");
    Check(plain.no_host_state.find("SGD cannot") == 0 && plain.host_state_bytes == 0 && plain.host_state_step_bytes == 0,
          "SGD keeps its state on the device, by name: " + plain.no_host_state);
    changed.grad_accum_steps = 4;
    const auto accumulated = EstimateTrainingMemory(changed);
    Check(accumulated.host_state_step_bytes == adam.host_state_step_bytes + 2 * weights,
          "accumulation counts in the step with the state in the host's memory too");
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
    // As test_optimizer_state_in_host.cpp measures them
    Check(LayerByLayerStepBytes(small, 2, true, true, true) == 5 * kSmall && LayerByLayerStepBytes(large, 2, true, true, true) == 3 * kLarge &&
              LayerByLayerStepBytes(large, 2, false, true, true) == 5 * kLarge,
          "state in the host's memory: one tensor's on the device at a time, and its new values");
    Check(LayerByLayerStepBytes({{"layer0.a", kLarge}, {"layer0.b", kSmall}}, 2, true, true, true) == 3 * kLarge,
          "state in the host's memory: it goes back with no copy beside a new weight that waits for its layer's last");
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

// One stage of a stack that is cut in two: the two hold the whole model's
// weights, gradients, moments and values, and what crosses twice.
void CheckStages() {
    using Layers = std::vector<std::pair<T, std::map<std::string, std::string>>>;
    const std::vector<std::tuple<std::string, std::string, Layers>> graphs{
        {"Dense stack", "[32]",
         {{T::Dense, {{"units", "64"}}}, {T::BatchNorm, {}}, {T::ReLU, {}}, {T::Dense, {{"units", "16"}}}, {T::Dense, {{"units", "4"}}}}},
        {"images", "[8, 8, 3]",
         {{T::Conv2D, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "1"}}}, {T::ReLU, {}}, {T::Flatten, {}}, {T::Dense, {{"units", "2"}}}}},
        {"two LSTMs", "[32, 8]",
         {{T::LSTM, {{"hidden_size", "16"}, {"return_sequences", "true"}}},
          {T::LSTM, {{"hidden_size", "8"}, {"return_sequences", "false"}}}, {T::Dense, {{"units", "2"}}}}}};
    for (const auto& [name, input, layers] : graphs) {
        auto config = Chain(input, layers);
        config.batch_size = 4;
        config.optimizer_type = T::Adam;
        const auto whole = EstimateTrainingMemory(config);
        const size_t end = config.layers.size();
        const ModelStageRange all{0, end};
        const auto one = EstimateTrainingMemory(config, &all);
        Check(whole.available && one.total_bytes == whole.total_bytes && one.PeakWithCheckpointBytes() == whole.PeakWithCheckpointBytes(),
              name + ": one stage of every layer is the whole model");
        for (size_t cut = 1; cut < layers.size(); ++cut) {
            const std::string where = name + ", cut before layer " + std::to_string(cut) + ": ";
            const ModelStageRange first{0, cut}, last{cut, end};
            ModelLayers read;
            std::string error;
            Check(ReadModelLayers(config, read, error, &last) && !read.provenance.empty() &&
                      read.provenance.front().compiled_layer_index == cut && read.provenance.back().compiled_layer_index == end - 1,
                  where + "the last stage's layers only " + error);
            const auto a = EstimateTrainingMemory(config, &first), b = EstimateTrainingMemory(config, read);
            Check(a.available && b.available, where + "both stages have an estimate: " + a.unavailable_reason + b.unavailable_reason);
            Check(a.parameter_bytes + b.parameter_bytes == whole.parameter_bytes &&
                      a.gradient_bytes + b.gradient_bytes == whole.gradient_bytes &&
                      a.optimizer_bytes + b.optimizer_bytes == whole.optimizer_bytes &&
                      a.state_bytes + b.state_bytes == whole.state_bytes,
                  where + "the stages hold the model's weights, gradients, moments and statistics between them");
            Check(a.activation_bytes + b.activation_bytes == whole.activation_bytes + Count(config.layers[cut].input_shape) * 4 * 4,
                  where + "what crosses is held on both sides");
            Check((std::max)(a.backward_elements_per_sample, b.backward_elements_per_sample) == whole.backward_elements_per_sample &&
                      (std::max)(a.checkpoint_bytes, b.checkpoint_bytes) == whole.checkpoint_bytes,
                  where + "one of them has the largest layer");
            Check(a.total_bytes < whole.total_bytes && b.total_bytes < whole.total_bytes, where + "each needs less than the whole");
        }
    }
    const ModelStageRange past{0, 99};
    Check(!EstimateTrainingMemory(Chain("[8]", {{T::Dense, {{"units", "2"}}}}), &past).available,
          "a stage past the last layer has no estimate");
}

struct Measured {
    uint64_t total = 0;   // ArrayFire's, after the step: at least the peak
    uint64_t in_use = 0;  // the most seen during the step: at most the peak
};

// `one_step` over and over. `before`: what was held before its model was built.
Measured MeasureRepeated(const DeviceBytes& before, const std::function<void()>& one_step) {
    Measured most;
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
        one_step();
        af::sync();
        if (watch) {
            const size_t seen = watch->Stop();
            readings += watch->Readings();
            if (seen > before.in_use) most.in_use = (std::max)(most.in_use, static_cast<uint64_t>(seen - before.in_use));
        }
        if (step == 2) most.total = HeldBytes().total - before.total;
    }
    return most;
}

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
        most = MeasureRepeated(before, [&] {
            Tensor batch = Tensor::Zeros(shape);
            const Tensor output = built.model->Forward(batch);
            const Tensor target = Tensor::Ones(output.Shape());
            built.loss->Forward(output, target);
            built.model->Backward(built.loss->Backward(output, target));
            auto gradients = built.model->GetGradients();
            ApplyOptimizerStep(*built.model, *built.optimizer, gradients, settings);
        });
    }
    return most;
}

// Steps of one part of a model of Dense layers (MSE), its batch in pieces, every
// piece's forward before the first backward: the most a part has to keep.
Measured MeasurePart(const TrainingConfiguration& config, const ModelStageRange& part, size_t pieces) {
    af::sync();
    af::deviceGC();
    const DeviceBytes before = HeldBytes();
    std::string error;
    const auto stage = ModelStage::Build(config, part, error, nullptr, pieces);
    if (!stage) throw std::runtime_error(error);
    stage->Model().SetTraining(true);
    const size_t rows = static_cast<size_t>(config.batch_size);
    // The batch and what comes from the other parts are in the host's memory
    Batch batch;
    batch.data = Tensor(std::vector<size_t>{rows, Count(config.layers[part.first_layer].input_shape)});
    batch.data.MutableData<float>();
    batch.size = rows;
    const size_t count = stage->PiecesOf(rows);
    std::vector<size_t> outputs;  // of each piece
    return MeasureRepeated(before, [&] {
        outputs.clear();
        const auto forward = [&](const StagePiece& piece) {
            const Tensor output = stage->IsFirst() ? stage->ForwardBatch(batch, piece) : stage->Forward(stage->RowsOf(batch.data, piece), piece);
            outputs = output.Shape();
            return output;
        };
        const auto host = [](const std::vector<size_t>& shape) {
            Tensor values(shape);
            std::fill_n(values.MutableData<float>(), values.NumElements(), 1.0f);
            return values;
        };
        if (!stage->IsLast())
            for (size_t p = 1; p <= count; ++p) forward({p, count});
        for (size_t p = 1; p <= count; ++p) {
            if (!stage->IsLast()) {
                stage->Backward(host(outputs), {p, count}, 1.0);
                continue;
            }
            const Tensor predictions = forward({p, count});
            const Tensor targets = host(outputs);
            TrainingStepInput step;
            step.targets = &targets;
            step.size = outputs[0];
            stage->LossAndBackward(predictions, step, {p, count});
        }
        stage->Step();
    });
}

// The estimate's optimizer step on this device: on the CPU without its queue an
// old value is not kept until its work has run.
uint64_t StepBytesHere(const TrainingConfiguration& config, const ModelLayers& layers, const ModelMemoryEstimate& estimate) {
    if (af::getActiveBackend() != AF_BACKEND_CPU || cpu_queue) return estimate.optimizer_step_bytes;
    std::map<std::string, uint64_t> trained;
    for (const auto& tensor : layers.state) trained[tensor.name] = Count(*tensor.shape) * 4;
    const bool adam = config.optimizer_type == T::Adam;
    const size_t kept = estimate.optimizer_tensors_per_parameter;
    return estimate.optimizer_step_bytes + LayerByLayerStepBytes(trained, kept, adam, false) -
           LayerByLayerStepBytes(trained, kept, adam, true);
}

// A part's batch in pieces: what the estimate adds and takes away, and real steps.
void CheckPieces() {
    const auto stack = [](const std::string& units, size_t layers, int batch) {
        std::vector<std::pair<T, std::map<std::string, std::string>>> dense(layers, {T::Dense, {{"units", units}}});
        dense.back().second["units"] = "16";  // the targets, which are as wide, are not the model's memory
        auto config = Chain("[" + units + "]", dense);
        config.batch_size = batch;
        config.optimizer_type = T::SGD;  // its step holds little: the backward pass is the peak
        config.learning_rate = 0.001f;
        return config;
    };
    const auto small = stack("16", 6, 8);
    const ModelStageRange first{0, 2}, middle{2, 4}, last{4, 6}, whole{0, 6};
    using Parts = std::vector<std::pair<std::string, ModelStageRange>>;
    for (const auto& [name, part] : Parts{{"the first part", first}, {"a part in the middle", middle}, {"the last part", last}, {"the whole model", whole}}) {
        const auto one = EstimateTrainingMemory(small, &part), four = EstimateTrainingMemory(small, &part, 4);
        const uint64_t kept = part.first_layer == 2 ? 6 * 16 * 4 : 0;  // the inputs of the three other pieces
        Check(four.activation_bytes == one.activation_bytes / 4 + kept, name + ": one piece's activations, and the inputs kept");
        Check(four.gradient_bytes == one.gradient_bytes && four.parameter_bytes == one.parameter_bytes &&
                  four.optimizer_bytes == one.optimizer_bytes,
              name + ": its tensors are the same");
        // One Dense: a weight of 16 x 16 and a bias of 16. In one piece a new
        // weight's gradient; in several the layer's two, and those that are added.
        const uint64_t passes = one.backward_elements_per_sample * 4;
        Check(one.backward_bytes == passes * 8 + 256 * 4, name + ": one piece makes a new gradient");
        const uint64_t adding = af::getActiveBackend() == AF_BACKEND_CPU ? 272 : 256;
        Check(four.backward_bytes == passes * 2 + (272 + adding) * 4, name + ": a piece's gradients of a layer and their sum");
    }

    std::printf("  %-44s %8s %8s %8s %8s\n", "MiB", "estimate", "in use", "total", "/in use");
    const bool cpu = af::getActiveBackend() == AF_BACKEND_CPU;
    const auto measure = [&](const TrainingConfiguration& config, const std::string& name, const ModelStageRange& part, size_t pieces) {
        ModelLayers layers;
        std::string error;
        Check(ReadModelLayers(config, layers, error, &part), name + ": " + error);
        const auto estimate = EstimateTrainingMemory(config, layers, pieces);
        const Measured measured = MeasurePart(config, part, pieces);
        const uint64_t held = estimate.total_bytes - (std::max)(estimate.backward_bytes, estimate.optimizer_step_bytes);
        const double total = static_cast<double>(held + (std::max)(estimate.backward_bytes, StepBytesHere(config, layers, estimate)));
        const double ratio = total / static_cast<double>(measured.in_use);
        const std::string what = name + ", pieces: " + std::to_string(pieces);
        std::printf("  %-44s %8.1f %8.1f %8.1f %8.2f\n", what.c_str(), total / kMiB, measured.in_use / kMiB, measured.total / kMiB, ratio);
        // Over in pieces: without its queue the CPU lets a sum's old value go at
        // once, and a middle part has one input less when the sums are there.
        if (!cpu || !cpu_queue) Check(ratio > 0.97 && ratio < 1.2, what + ": the estimate is " + std::to_string(ratio) + " of the peak");
        return measured.in_use;
    };
    const auto wide_batch = stack("1024", 6, 4096), many_layers = stack("1024", 12, 64);
    for (const auto& [name, part] : Parts{{"first part", first}, {"part in the middle", middle}, {"last part", last}}) {
        const uint64_t one = measure(wide_batch, "4096 rows of 1024, " + name, part, 1);
        const uint64_t four = measure(wide_batch, "4096 rows of 1024, " + name, part, 4);
        if (!cpu || !cpu_queue) Check(four < one * 7 / 10, name + ": four pieces need less where the activations are most");
    }
    constexpr uint64_t kWeight = 1024 * 1024 * 4;
    for (const auto& [name, part] : Parts{{"first 10 layers", {0, 10}}, {"10 in the middle", {1, 11}}, {"last 10", {2, 12}}}) {
        const uint64_t one = measure(many_layers, "64 rows of 1024, " + name, part, 1);
        const uint64_t four = measure(many_layers, "64 rows of 1024, " + name, part, 4);
        if (!cpu || !cpu_queue)
            Check(four < one + kWeight * 3 / 2, name + ": four pieces add no second set of gradients (" +
                                                    std::to_string((static_cast<double>(four) - static_cast<double>(one)) / kMiB) + " MiB more)");
    }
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
    // A wide block exposes the cost of retaining more than one pass's gradients.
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
    cross(48, 96, 64, 32);
    cases.back().at_most = 1.15;
    cross(96, 48, 64, 32);
    cases.back().at_most = 1.15;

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
        const uint64_t step = StepBytesHere(config, layers, estimate);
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

    config = Chain("[64, 8]", {{T::TransformerEncoder, {{"d_model", "8"}, {"num_heads", "2"},
                                                        {"dim_feedforward", "16"}, {"dropout", "0.1"}}},
                               {T::Flatten, {}}, head});
    const auto [encoder_af, encoder_fused] = both(config);
    Check(encoder_af.available && encoder_fused.available &&
              encoder_af.activation_elements_per_sample - encoder_fused.activation_elements_per_sample ==
                  2 * (weights - 2 * 64),
          "a fused encoder does not retain square attention probabilities and a dropout mask");

    const auto graph = test::cross_attention_graph::CrossAttentionGraph({160, 64}, {64}, 64, 4, 2, false);
    auto cross = Compile(graph.nodes, graph.links);
    const auto at = std::find_if(cross.layers.begin(), cross.layers.end(),
                                 [](const auto& l) { return l.type == T::CrossAttention; });
    const auto index = static_cast<size_t>(at - cross.layers.begin());
    const auto requests = ProviderRequestsForLayer(cross, index, CaptureCurrentNeuralDeviceTarget(), true);
    Check(requests.size() == 2 && requests[0].op == NeuralOp::AttentionForward &&
              requests[1].op == NeuralOp::AttentionBackward && requests[0].seq == 64 &&
              requests[0].kv_seq == 96 && requests[1].kv_seq == 96 && requests[0].heads == 4 &&
              requests[0].kv_heads == 4 && !requests[0].causal && requests[0].key_lengths && requests[1].key_lengths,
          "cross attention passes the key mask requirement to both provider requests");
    auto padded = requests.at(0);
    padded.kv_seq = size_t{1} << 24;
    Check(attention_contract::Error(padded).empty(), "the largest consecutive Float32 key count is exact");
    ++padded.kv_seq;
    Check(attention_contract::Error(padded).find("precision") != std::string::npos,
          "fused attention declines a padded length it would round");
    padded.key_lengths = false;
    Check(attention_contract::Error(padded).empty(), "the precision limit applies only to a padded key count");
    const auto [cross_af, cross_fused] = both(cross);
    Check(cross_af.available && cross_fused.available &&
              cross_af.activation_elements_per_sample > cross_fused.activation_elements_per_sample,
          "a fused cross-attention layer avoids materialized scores");
    Check(cross_af.not_counted.empty() &&
              cross_af.activation_elements_per_sample - cross_fused.activation_elements_per_sample ==
                  4 * 64 * 96 - 64 * 64,
          "unfused rectangular score storage replaces the extra fused context");
    cross.output_pin_shapes.clear();
    const auto missing = EstimateTrainingMemory(cross);
    Check(!missing.available && missing.unavailable_reason.find("Key and Value") != std::string::npos,
          "unknown cross attention pin shapes cannot silently fall back to a square estimate");
    Check(!LayerProviderShapesKnown(cross, index) &&
              ProviderRequestsForLayer(cross, index, CaptureCurrentNeuralDeviceTarget(), false).empty(),
          "an unknown key shape cannot be inferred from the query");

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
    run("checked memory arithmetic", CheckMemoryBounds);
    run("step settings", CheckStepSettings);
    run("layers on a provider", CheckProviderLayers);
    run("large images", CheckLargeImages);
    run("stages of a model", CheckStages);
    run("a batch in pieces", CheckPieces);
    run("a large model", CheckLargeModel);
    run("measured steps", CheckMeasured);
    run("every layer", CheckFamilies);
    run("examples", CheckExamples);
    run("sounds", CheckSounds);  // last: it tells the compiler of recordings under every name
    std::cout << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
