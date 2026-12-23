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
#include "preference_model_test_util.h"

#include "../src/core/execution_device_context.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_memory_estimate.h"
#include "../src/core/optimizer_step.h"
#include "../src/core/provider_placement.h"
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
                  std::this_thread::yield();
              }
          }) {}
    ~InUseWatch() { Stop(); }
    size_t Stop() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
        return most_;
    }

private:
    int device_;
    af::Backend backend_;
    std::atomic<bool> stop_{false};
    std::atomic<size_t> most_{0};
    std::thread thread_;
};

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
    same("gradient bytes", estimate.gradient_bytes, (trained + frozen) * 4);
    same("optimizer tensors", estimate.optimizer_tensors_per_parameter, built.optimizer->StateTensorsPerParameter());

    uint64_t outputs = config.input_shape.empty() ? config.input_size : Count(config.input_shape);
    uint64_t caches = 0, working = 0, largest = 0, second = 0;
    const auto add = [&](uint64_t output) {
        outputs += output;
        second = (std::max)(second, (std::min)(largest, output));
        largest = (std::max)(largest, output);
    };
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
        if (seen.insert(entry.compiled_layer_index).second) add(Count(entry.output_shape));
        const Module* module = built.model->LayerModule(*entry.module_index);
        caches += module->CachedElementsPerSample(entry.input_shape);
        working = (std::max)(working, static_cast<uint64_t>(module->BackwardWorkingElementsPerSample(entry.input_shape)));
    }
    for (const int op : config.graph_op_node_ids)
        if (const auto shapes = config.graph_op_output_shapes.find(op); shapes != config.graph_op_output_shapes.end())
            for (const auto& shape : shapes->second) add(Count(shape));
    same("outputs", estimate.output_elements_per_sample, outputs);
    same("activations", estimate.activation_elements_per_sample, outputs + caches);
    same("backward", estimate.backward_elements_per_sample,
         (config.RunsOnGraphRuntime() ? outputs : largest + second) + working);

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

// Real steps of a Chain (MSE): forward, loss, backward, optimizer.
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
        for (int step = 0; step < 3; ++step) {
            if (step == 2) {  // the first makes the moments
                af::sync();
                af::deviceGC();
            }
            std::optional<InUseWatch> watch;
            if (step == 2) watch.emplace();
            Tensor batch = Tensor::Zeros(shape);
            const Tensor output = built.model->Forward(batch);
            const Tensor target = Tensor::Ones(output.Shape());
            built.loss->Forward(output, target);
            built.model->Backward(built.loss->Backward(output, target));
            auto gradients = built.model->GetGradients();
            ApplyOptimizerStep(*built.model, *built.optimizer, gradients, settings);
            af::sync();
            if (watch) most.in_use = watch->Stop() - before.in_use;
        }
        most.total = HeldBytes().total - before.total;
    }
    return most;
}

void CheckMeasured() {
    using Layers = std::vector<std::pair<T, std::map<std::string, std::string>>>;
    const Layers dense(6, {T::Dense, {{"units", "2048"}}});
    const auto conv = [](const char* filters) {
        return std::pair<T, std::map<std::string, std::string>>{
            T::Conv2D, {{"filters", filters}, {"kernel_size", "3"}, {"padding", "1"}}};
    };
    const std::pair<T, std::map<std::string, std::string>> relu{T::ReLU, {}}, head{T::Dense, {{"units", "2"}}},
        lstm{T::LSTM, {{"hidden_size", "256"}, {"return_sequences", "true"}}},
        last_step{T::LSTM, {{"hidden_size", "256"}, {"return_sequences", "false"}}},
        encoder{T::TransformerEncoder, {{"d_model", "128"}, {"num_heads", "4"}, {"dim_feedforward", "512"}}};
    struct Case {
        std::string name, shape;
        Layers layers;
        int batch;
        double at_least;  // of the peak, on the CPU without its queue: as measured, with room for other sizes
        std::function<void(TrainingConfiguration&)> change;
    };
    const std::vector<Case> cases = {
        {"Dense stack", "[2048]", dense, 64, 0.97, {}},
        {"Dense stack, SGD", "[2048]", dense, 64, 0.97, [](TrainingConfiguration& c) { c.optimizer_type = T::SGD; }},
        {"Dense stack, L2", "[2048]", dense, 64, 0.97, [](TrainingConfiguration& c) { c.regularization_l2 = 0.01f; }},
        {"Dense stack, batch 4096", "[2048]", dense, 4096, 0.9, {}},
        {"convolutions", "[32, 32, 8]", {conv("32"), relu, conv("32"), relu, conv("32"), relu, {T::Flatten, {}}, head}, 64, 0.9, {}},
        {"LSTM", "[64, 64]", {lstm, last_step, head}, 64, 0.8, {}},
        {"encoder", "[128, 128]", {encoder, encoder, {T::Flatten, {}}, head}, 32, 0.7, {}},
    };
    const bool cpu = af::getActiveBackend() == AF_BACKEND_CPU;
    std::printf("  %-26s %8s %8s %8s %8s %8s %8s %8s %8s\n", "MiB", "held", "backward", "step", "estimate", "in use",
                "total", "/in use", "/total");
    for (const Case& c : cases) {
        auto config = Chain(c.shape, c.layers);
        config.batch_size = c.batch;
        config.optimizer_type = T::Adam;
        config.learning_rate = 0.001f;
        if (c.change) c.change(config);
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
        std::printf("  %-26s %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.2f %8.2f\n", c.name.c_str(), held / kMiB,
                    estimate.backward_bytes / kMiB, step / kMiB, total / kMiB, measured.in_use / kMiB,
                    measured.total / kMiB, ratio, total / static_cast<double>(measured.total));
        // A provider's LSTM keeps nothing between its passes and works in
        // buffers of its own, which ArrayFire does not count
        const bool uncounted = c.name == "LSTM" &&
                               SelectLayerProvider(ProviderRequestsForLayer(config, 0, CaptureCurrentNeuralDeviceTarget())).provider;
        if (uncounted) std::printf("  (the LSTM ran on the device's provider: not compared)\n");
        else if (!cpu) Check(ratio > 0.6 && ratio < 1.6, c.name + ": the estimate is " + std::to_string(ratio) + " of the peak");
        if (cpu && !cpu_queue)
            Check(ratio > c.at_least && ratio < 1.05, c.name + ": the estimate is " + std::to_string(ratio) + " of the peak");
        const auto unsaid = std::count_if(c.layers.begin(), c.layers.end(), [](const auto& layer) {
            return layer.first == T::LSTM || layer.first == T::TransformerEncoder;
        });
        Check(estimate.available && estimate.not_counted.size() == static_cast<size_t>(unsaid),
              c.name + ": each recurrent or attention layer is named as not counted, and nothing else");
    }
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
    run("a large model", CheckLargeModel);
    run("measured steps", CheckMeasured);
    run("every layer", CheckFamilies);
    run("examples", CheckExamples);
    std::cout << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
