// What a graph of Paired Embeddings and Matching Pairs Loss does in one step, and
// what else reads such a model (TOFIX222). The set, the graph and the run are
// matching_pairs_run_test_util.h's.
//
// - No optimizer that decays, whatever its Weight Decay Exclude says, and no
//   Regularization penalty reaches the scale or the bias: one step with it
//   leaves them, bit for bit, where the step without it does.
// - The text, which the model reads and the loss reads too, goes to the device
//   once a batch: after a step one device buffer holds it.
// - Each step's lengths reach the loss, and none is left from the step before.
// - Every weight's gradient is the slope of the loss, by central differences.
// - The scale is held at 100 after an optimizer step, jointly or tensor by
//   tensor, and after a load; a new start from a checkpoint keeps it.
// - A frozen Paired Embeddings; validation every second epoch; Local Debug with
//   its layer capture; the model summary and the memory estimate; a .cyxmodel
//   saved and loaded again; cross-validation's refusal.
//
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "matching_pairs_run_test_util.h"

#include "../src/core/cross_validation_runner.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/dense_optimizer_node.h"
#include "../src/core/frozen_layers.h"
#include "../src/core/graph_executable_model.h"
#include "../src/core/layer_capture.h"
#include "../src/core/matching_pairs.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_exporter.h"
#include "../src/core/model_importer.h"
#include "../src/core/model_memory_estimate.h"
#include "../src/core/model_summary_presentation.h"
#include "../src/core/optimizer_step.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_pass.h"

#include <cyxwiz/layers/paired_embeddings.h>
#include <cyxwiz/losses/matching_pairs.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/sgd.h>

#include <af/internal.h>
#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace runs = cyxwiz::test::pair_runs;
namespace paired = cyxwiz::test::paired_graph;
using runs::Entry;
using runs::Run;
using runs::Weights;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
bool Ends(const std::string& text, const std::string& end) {
    return text.size() >= end.size() && text.compare(text.size() - end.size(), end.size(), end) == 0;
}

const std::vector<std::string> kForms = {"softmax", "sigmoid"};

cyxwiz::TrainingConfiguration Compiled(const paired::MatchingPairs& m) {
    cyxwiz::TrainingConfiguration config = paired::Compile(m.g);
    if (config.HasErrors()) throw std::runtime_error("the graph does not compile: " + paired::ErrorsOf(config));
    config.early_stopping_patience = 0;
    config.save_best_checkpoint = false;
    return config;
}

// "layer6." of the Paired Embeddings.
std::string PairsPrefix(const Weights& weights) {
    for (const auto& [name, values] : weights)
        if (Ends(name, ".log_scale")) return name.substr(0, name.size() - std::string("log_scale").size());
    throw std::runtime_error("the model has no scale");
}

// The names of the scale and, for Sigmoid, the bias.
std::set<std::string> PairsNames(const Weights& weights) {
    std::set<std::string> names;
    const std::string prefix = PairsPrefix(weights);
    for (const auto& [name, values] : weights)
        if (name.rfind(prefix, 0) == 0) names.insert(name);
    return names;
}

// ----------------------------------------- 1. no decay and no penalty --

void TestNoDecay(const Entry& entry, const fs::path& work) {
    std::cout << "the scale and the bias are never decayed or penalised\n";
    for (const std::string& form : kForms) {
        // One step over the whole Train part: the same gradients with and
        // without the decay, so what differs after it is the decay's.
        const cyxwiz::TrainingConfiguration plain =
            Compiled(runs::PairsGraph(form, 1, static_cast<int>(runs::kTrainRows)));
        struct Case {
            std::string name;
            gui::NodeType optimizer;
            float decay = 0.0f, l1 = 0.0f, l2 = 0.0f;
            std::string exclude = "none";
        };
        using T = gui::NodeType;
        for (const Case& c : std::vector<Case>{{"AdamW", T::AdamW, 0.5f},
                                               {"AdamW but not biases", T::AdamW, 0.5f, 0.0f, 0.0f, "norms_and_biases"},
                                               {"AdamW but not embeddings", T::AdamW, 0.5f, 0.0f, 0.0f, "norms_biases_embeddings"},
                                               {"SGD", T::SGD, 0.5f},
                                               {"SGD but not biases", T::SGD, 0.5f, 0.0f, 0.0f, "norms_and_biases"},
                                               {"SGD and L1", T::SGD, 0.0f, 0.1f},
                                               {"SGD and L2", T::SGD, 0.0f, 0.0f, 0.1f},
                                               {"SGD, L1 and L2", T::SGD, 0.0f, 0.1f, 0.1f},
                                               {"LAMB", T::LAMB, 0.5f},
                                               {"Lion", T::Lion, 0.5f},
                                               {"Adamax", T::Adamax, 0.5f},
                                               {"RAdam", T::RAdam, 0.5f},
                                               {"Adafactor", T::Adafactor, 0.5f},
                                               {"Muon", T::Muon, 0.5f},
                                               {"ASGD", T::ASGD, 0.5f},
                                               {"LARS", T::LARS, 0.5f}}) {
            const auto stepped = [&](bool decays) {
                cyxwiz::TrainingConfiguration config = plain;
                config.optimizer_type = c.optimizer;
                config.weight_decay = decays ? c.decay : 0.0f;
                if (cyxwiz::DenseOptimizerType(c.optimizer)) config.dense_options = {{"weight_decay", config.weight_decay}};
                config.weight_decay_exclude = decays ? c.exclude : "none";
                config.regularization_l1 = decays ? c.l1 : 0.0f;
                config.regularization_l2 = decays ? c.l2 : 0.0f;
                return runs::TrainPairs(entry, config, work / "decay");
            };
            const Run without = stepped(false), with = stepped(true);
            if (!without.Completed() || !with.Completed()) {
                Check(false, form + ", " + c.name + ": " + without.Status() + ", " + with.Status());
                continue;
            }
            const std::set<std::string> pairs = PairsNames(without.weights);
            std::string touched;
            size_t decayed = 0;
            for (const auto& [name, values] : without.weights) {
                const bool same = with.weights.at(name) == values;
                if (pairs.count(name) && !same) touched += name + " ";
                decayed += !pairs.count(name) && !same;
            }
            // The other 6 weights are biases: they start at 0, where a first decay does nothing.
            const size_t expected = c.exclude == "norms_biases_embeddings" ? 6 : 7;
            Check(pairs.size() == (form == "sigmoid" ? 2u : 1u) && touched.empty() && decayed == expected,
                  form + ", " + c.name + ": the step leaves them alone and shrinks " + std::to_string(decayed) +
                      " of the other weights " + touched);
        }
    }
}

// --------------------------------------------- 2. one upload a batch --

void TestOneUpload(const Entry& entry) {
    std::cout << "the text goes to the device once a batch\n";
    const paired::MatchingPairs m = runs::PairsGraph("softmax", 1, 8);
    const auto config = Compiled(m);
    const auto batcher = runs::PairsBatcher(entry, config, 8);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    const auto loss = cyxwiz::BuildLossFromConfig(config);
    if (!built.ok() || !loss) return Check(false, "it builds: " + built.error_message);
    cyxwiz::TrainingPassBatches batches(*batcher, config);
    cyxwiz::TrainingStepInput step;
    size_t batches_seen = 0, buffers = 0;
    while (batches.Next(step)) {
        const cyxwiz::BatchField* text = step.batch->FindField("text");
        const cyxwiz::Tensor pairs = cyxwiz::ForwardStep(*built.model, config, step);
        (void)cyxwiz::StepLossForward(*loss, pairs, step);
        cyxwiz::BackwardStep(*built.model, *loss, pairs, step);
        // The model's text, and the loss's: the batch's own part.
        const cyxwiz::Tensor models = built.model->OutputOf(m.g.loader, config.FieldNamed("text")->pin_id);
        const af::array read_by_model = models.GetSemanticArray(), read_by_loss = step.targets->GetSemanticArray();
        const std::set<const void*> held = {af::getRawPtr(read_by_model), af::getRawPtr(read_by_loss)};
        Check(step.targets == &text->values, "the loss reads the batch's own text");
        buffers += held.size();
        ++batches_seen;
    }
    Check(batches_seen == 4 && buffers == batches_seen,
          std::to_string(buffers) + " device buffers held the text of " + std::to_string(batches_seen) + " batches");
}

// ------------------------------------------- 3. each step's own lengths --

void TestLengths() {
    std::cout << "each step's lengths reach the loss, and only that step's\n";
    // Ids that are equal over the longest row: only the lengths tell rows apart.
    const auto step_of = [](size_t rows, std::vector<int32_t> own) {
        auto step = std::make_unique<std::pair<cyxwiz::Tensor, cyxwiz::TrainingStepInput>>();
        const std::vector<int64_t> ids(rows * 4, 5);
        step->first = cyxwiz::Tensor({rows, 4}, ids.data(), cyxwiz::DataType::Int64);
        step->second.targets = &step->first;
        step->second.size = rows;
        if (!own.empty())
            step->second.target_lengths = std::make_shared<const cyxwiz::SequenceLengths>(
                cyxwiz::Tensor({rows}, own.data(), cyxwiz::DataType::Int32), 4);
        return step;
    };
    const auto pairs_of = [](size_t rows) {
        std::vector<float> values(rows * 2 * 3);
        for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(1.3f * static_cast<float>(i) + 0.4f);
        return cyxwiz::Tensor({rows, 2, 3}, values.data());
    };
    for (const auto form : {cyxwiz::MatchingPairsForm::Softmax, cyxwiz::MatchingPairsForm::Sigmoid}) {
        cyxwiz::MatchingPairsLoss run(form);
        std::string words;
        bool same = true, told_apart = false;
        // Four rows of four lengths, a smaller batch whose first two are one
        // item, one given no lengths, and lengths again.
        const std::vector<std::pair<size_t, std::vector<int32_t>>> steps = {
            {4, {1, 2, 3, 4}}, {3, {2, 2, 4}}, {3, {}}, {3, {4, 1, 1}}};
        std::vector<float> three;
        for (const auto& [rows, own] : steps) {
            const auto step = step_of(rows, own);
            const cyxwiz::Tensor pairs = pairs_of(rows);
            const float loss = runs::Floats(cyxwiz::StepLossForward(run, pairs, step->second)).at(0);
            const auto gradient = runs::Floats(cyxwiz::StepLossGradient(run, pairs, step->second, 1.0f));
            cyxwiz::MatchingPairsLoss fresh(form);
            fresh.SetSequenceLengths(step->second.target_lengths);
            same = same && loss == runs::Floats(fresh.Forward(pairs, step->first)).at(0) &&
                   gradient == runs::Floats(fresh.Backward(pairs, step->first));
            if (rows == 3) three.push_back(loss);
            words += std::to_string(loss) + " ";
        }
        // The three batches of three hold the same ids: other lengths, another loss.
        told_apart = three.at(0) != three.at(1) && three.at(1) != three.at(2) && three.at(0) != three.at(2);
        Check(same && told_apart, std::string(cyxwiz::kPairFormWords[static_cast<size_t>(form)]) +
                                      ": every step is a new loss's given its own lengths: " + words);
    }
}

// ------------------------------------------------- 4. the gradients --

void TestGradients(const Entry& entry) {
    std::cout << "every weight's gradient is the slope of the loss\n";
    for (const std::string& form : kForms) {
        // A start where both sides of the scale's slope are felt, not the paper's steep one.
        const auto config = Compiled(runs::PairsGraph(form, 1, 8, {{"start_scale", "3"}, {"start_bias", "-1"}}));
        const auto batcher = runs::PairsBatcher(entry, config, 8);
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        const auto loss = cyxwiz::BuildLossFromConfig(config);
        cyxwiz::TrainingPassBatches batches(*batcher, config);
        cyxwiz::TrainingStepInput step;
        if (!built.ok() || !loss || !batches.Next(step)) return Check(false, "it builds: " + built.error_message);
        cyxwiz::IExecutableModel& model = *built.model;
        const auto loss_now = [&] {
            return static_cast<double>(
                runs::Floats(cyxwiz::StepLossForward(*loss, cyxwiz::ForwardStep(model, config, step), step)).at(0));
        };
        const cyxwiz::Tensor pairs = cyxwiz::ForwardStep(model, config, step);
        (void)cyxwiz::StepLossForward(*loss, pairs, step);
        cyxwiz::BackwardStep(model, *loss, pairs, step);
        std::map<std::string, std::pair<std::vector<size_t>, std::vector<float>>> gradients;
        for (const auto& [name, gradient] : model.GetGradients()) gradients[name] = {gradient.Shape(), runs::Floats(gradient)};
        const auto start = model.GetParameters();
        // The losses are Float32: their rounding is no fault of a gradient that
        // is small beside the loss.
        const double h = 1e-3, rounding = std::numeric_limits<float>::epsilon() * std::fabs(loss_now()) / h;
        double worst = 0.0;
        std::string where;
        size_t checked = 0;
        for (const auto& [name, weight] : start) {
            const auto found = gradients.find(name);
            if (found == gradients.end()) {
                Check(false, form + ": " + name + " has a gradient");
                continue;
            }
            // Along the gradient itself the slope is its length.
            const std::vector<float>& g = found->second.second;
            double length = 0.0;
            for (const float v : g) length += static_cast<double>(v) * v;
            length = std::sqrt(length);
            const auto at = [&](double shift) {
                std::vector<float> moved = runs::Floats(weight);
                for (size_t i = 0; i < moved.size(); ++i) moved[i] += static_cast<float>(shift * g[i] / length);
                model.SetParameters({{name, cyxwiz::Tensor(weight.Shape(), moved.data())}});
                return loss_now();
            };
            const double slope = (at(h) - at(-h)) / (2.0 * h);
            model.SetParameters({{name, weight}});
            const double off = std::max(0.0, std::fabs(slope - length) - rounding) / length;
            if (off > worst) worst = off, where = name;
            ++checked;
        }
        std::printf("    %s: %zu weights, the most off %.2g of its slope (%s)\n", form.c_str(), checked, worst, where.c_str());
        // Measured with this step: at most 0.003 off on the CPU and OpenCL, 0.0064 on CUDA, the rounding with it.
        Check(checked == start.size() && checked >= 11 && worst < 0.02,
              form + ": all " + std::to_string(checked) + " weights, the encoders' through both sides");
    }
}

// ------------------------------------------ 5. held at 100, and kept --

void TestHeldAndKept(const Entry& entry, const fs::path& work) {
    std::cout << "the scale is held at 100 and kept by a new start\n";
    const float most = std::log(cyxwiz::PairedEmbeddings::kMostScale);
    const auto same = [](float a, float b) { return std::fabs(a - b) <= 1e-6f * std::fabs(b); };
    const auto config = Compiled(runs::PairsGraph("sigmoid", 1, 8, {{"start_scale", "99"}}));
    for (const bool joint : {false, true}) {
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        if (!built.ok()) return Check(false, "it builds: " + built.error_message);
        const std::string scale = PairsPrefix(runs::WeightsOf(*built.model)) + "log_scale";
        // A gradient that asks for a far larger scale, and none for the others.
        std::map<std::string, cyxwiz::Tensor> gradients;
        for (const auto& [name, tensor] : built.model->GetParameters()) {
            const std::vector<float> values(tensor.NumElements(), name == scale ? -1.0f : 0.0f);
            gradients.emplace(name, cyxwiz::Tensor(tensor.Shape(), values.data()));
        }
        cyxwiz::AdamOptimizer adam(1.0);
        cyxwiz::AdamRoute route;
        cyxwiz::OptimizerStepSettings settings;
        if (joint) settings.joint_adam = &route;
        cyxwiz::ApplyOptimizerStep(*built.model, adam, gradients, settings);
        const float after = runs::One(runs::WeightsOf(*built.model), "log_scale");
        Check(same(after, most), std::string(joint ? "a joint" : "a tensor by tensor") + " Adam step of 1.0 from 99 ends at " +
                                     std::to_string(std::exp(after)));
    }

    for (const std::string& form : kForms) {
        paired::MatchingPairs m = runs::PairsGraph(form, 2, 8);
        const auto first_config = Compiled(m);
        const fs::path folder = work / ("first_" + form);
        const Run first = runs::TrainPairs(entry, first_config, folder, [&](cyxwiz::TrainingExecutor& executor) {
            executor.SetRunFolder(folder);
            executor.EnableResumeCheckpoints({"first"}, 1000, 0);
        });
        const auto kept = cyxwiz::RunResumeCheckpoints(folder);
        if (!first.Completed() || kept.empty()) {
            Check(false, "the first run kept a checkpoint: " + first.Status());
            continue;
        }
        std::string error;
        const auto checkpoint = cyxwiz::OpenCheckpoint(kept.back(), error);
        auto loaded = cyxwiz::BuildExecutableFromConfig(first_config);
        const bool read = checkpoint && loaded.ok() && checkpoint->LoadModel(*loaded.model, error);
        const Weights then = read ? runs::WeightsOf(*loaded.model) : Weights{};
        // A new run from it, at a rate too small to move a float.
        auto again = first_config;
        again.epochs = 1;
        again.optimizer_type = gui::NodeType::SGD;
        again.learning_rate = 1e-20f;
        again.initialize_from_checkpoint = kept.back().string();
        const Run second = runs::TrainPairs(entry, again, work / ("second_" + form));
        const auto fresh = cyxwiz::BuildExecutableFromConfig(first_config);
        const float start = fresh.ok() ? runs::One(runs::WeightsOf(*fresh.model), "log_scale") : 0.0f;
        Check(read && second.Completed() && second.weights == then && runs::One(then, "log_scale") != start,
              form + ": a new start from a checkpoint keeps its scale of " +
                  std::to_string(std::exp(runs::One(then, "log_scale"))) + ", " + second.Status() + error);

        // A package: its weights, the scale with them, and the same scores.
        const fs::path package = work / (form + ".cyxmodel");
        cyxwiz::ModelExporter exporter;
        const auto exported = exporter.ExportCyxModel(*first.model, nullptr, &first.metrics, paired::SavedGraphJson(m.g),
                                                      package.string(), cyxwiz::ExportOptions{});
        cyxwiz::ModelImporter importer;
        std::shared_ptr<cyxwiz::IExecutableModel> imported;
        // As an Engine that has not loaded the set opens it.
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("speech");
        const auto result = importer.ImportExecutableModel(package.string(), imported, cyxwiz::ImportOptions{});
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("speech", entry);
        if (!exported.success || !result.success || !imported) {
            Check(false, form + ": the package saves and loads: " + exported.error_message + result.error_message);
            continue;
        }
        const auto batcher = runs::PairsBatcher(entry, first.trained->config, 8);
        cyxwiz::TrainingPassBatches batches(*batcher, first.trained->config);
        cyxwiz::TrainingStepInput step;
        const bool given = batches.Next(step);
        first.model->SetTraining(false);
        imported->SetTraining(false);
        const auto scores = [&](cyxwiz::IExecutableModel& model) {
            return runs::Floats(cyxwiz::ForwardStep(model, first.trained->config, step));
        };
        Check(given && runs::WeightsOf(*imported) == first.weights && scores(*imported) == scores(*first.model),
              form + ": a .cyxmodel gives back every weight and the same two sides of a batch");

        // A file whose scale is above 100 is held as it loads.
        const std::string scale = PairsPrefix(first.weights) + "log_scale";
        const float above = 6.0f;
        imported->SetParameters({{scale, cyxwiz::Tensor({1}, &above)}});
        Check(same(runs::One(runs::WeightsOf(*imported), "log_scale"), most),
              form + ": a loaded scale of " + std::to_string(std::exp(above)) + " is held at 100");
    }
}

// ------------------------------- 6. what else walks a model's layers --

void TestFrozen(const Entry& entry, const fs::path& work) {
    std::cout << "a frozen Paired Embeddings, and a frozen encoder\n";
    paired::MatchingPairs m = runs::PairsGraph("sigmoid", 2, 8);
    m.g.Node(m.pairs).parameters[cyxwiz::frozen::kFrozen] = "true";
    m.g.Node(m.text_gru).parameters[cyxwiz::frozen::kFrozen] = "true";
    auto config = Compiled(m);
    config.optimizer_type = gui::NodeType::AdamW;
    config.weight_decay = 0.5f;
    config.regularization_l2 = 0.1f;
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    const Run run = runs::TrainPairs(entry, config, work / "frozen");
    if (!built.ok() || !run.Completed()) return Check(false, "it trains: " + run.Status() + built.error_message);
    const std::set<std::string> frozen = built.model->GetFrozenParameterNames();
    const std::set<std::string> pairs = PairsNames(run.weights);
    const auto start = runs::WeightsOf(*built.model);
    Check(std::includes(frozen.begin(), frozen.end(), pairs.begin(), pairs.end()) && frozen.size() > pairs.size(),
          "the scale and the bias are among the " + std::to_string(frozen.size()) + " frozen weights");
    const bool kept = std::all_of(pairs.begin(), pairs.end(),
                                  [&](const std::string& name) { return run.weights.at(name) == start.at(name); });
    Check(pairs.size() == 2 && kept &&
              run.metrics.loss_history.back() != run.metrics.loss_history.front(),
          "they end where they began, and the rest trains");
}

void TestValidationEverySecondEpoch(const Entry& entry, const fs::path& work) {
    std::cout << "validation every second epoch\n";
    auto config = Compiled(runs::PairsGraph("softmax", 5, 8));
    config.validation_freq = 2;
    const Run run = runs::TrainPairs(entry, config, work / "second_epochs");
    size_t validated = 0;
    for (const float loss : run.epoch_val_losses) validated += cyxwiz::EpochValidated(loss);
    const bool none = std::none_of(run.epoch_accuracies.begin(), run.epoch_accuracies.end(),
                                   [](float a) { return cyxwiz::IsAccuracy(a); });
    Check(run.Completed() && run.metrics.loss_history.size() == 5 && validated == 3 && none,
          "epochs 2, 4 and the last validate, none with an accuracy (" + std::to_string(validated) + ") " + run.Status());
}

void TestLocalDebug() {
    std::cout << "Local Debug and its layer capture\n";
    for (const std::string& form : kForms) {
        const paired::MatchingPairs m = runs::PairsGraph(form, 1, 8);
        auto config = Compiled(m);
        cyxwiz::test::PinTrainingDevice();
        // One recording picked: the loss compares rows, so others of its part come with it.
        cyxwiz::DebugSampleRequest request;
        request.index = 3;
        const auto sample = cyxwiz::MakeDebugSample(config, request);
        const size_t rows = sample.item_indices.size();
        Check(rows > 1 && rows <= cyxwiz::kDebugComparisonRows && sample.item_indices.front() == 3 &&
                  std::set<size_t>(sample.item_indices.begin(), sample.item_indices.end()).size() == rows,
              form + ": the picked recording first, then others of its part: " + sample.description);
        if (!sample.ok() || !sample.named_sample) {
            Check(false, form + ": Local Debug finds rows of the set " + sample.unavailable);
            continue;
        }
        cyxwiz::DebugExecutor debug(config);
        debug.SetNamedSample(sample.named_sample, sample.description);
        debug.SetLayerCapture({});
        const auto result = debug.Run();
        bool output = false, gradient = false;
        if (result.layer_capture)
            for (const auto& layer : result.layer_capture->Layers()) {
                if (layer.node_name != "Pairs") continue;
                const auto* made = layer.Find(cyxwiz::CapturedTensorRole::Output);
                output = made && made->tensor.Shape() == std::vector<size_t>{rows, 2, form == "sigmoid" ? 7u : 6u};
                gradient = layer.Find(cyxwiz::CapturedTensorRole::Gradient, "log_scale") != nullptr;
            }
        Check(result.success && result.loss_finite && output && gradient,
              form + ": one step on them, with both sides and the scale's gradient captured " + result.failure_summary);
    }
}

void TestSummaryAndEstimate() {
    std::cout << "the model summary and the memory estimate\n";
    for (const std::string& form : kForms) {
        const paired::MatchingPairs m = runs::PairsGraph(form, 1, 8);
        const auto config = Compiled(m);
        cyxwiz::ModelSummaryInputs inputs;
        inputs.state = cyxwiz::LiveCompileState::Compiled;
        inputs.config = &config;
        inputs.parameters_counted = true;
        for (size_t i = 0; i < config.layers.size(); ++i)
            inputs.layer_parameters[i] = config.layers[i].node_id == m.pairs ? (form == "sigmoid" ? 2 : 1) : 0;
        const auto summary = cyxwiz::BuildModelSummary(inputs);
        const auto row = std::find_if(summary.rows.begin(), summary.rows.end(),
                                      [&](const auto& r) { return r.node_id == m.pairs; });
        Check(row != summary.rows.end() && row->output_shape == std::vector<size_t>{2, form == "sigmoid" ? 7u : 6u} &&
                  row->parameters == (form == "sigmoid" ? 2 : 1),
              form + ": the summary's row says " + (row == summary.rows.end() ? std::string("nothing") : row->output + ", " + row->how));
        const auto estimate = cyxwiz::EstimateTrainingMemory(config);
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        uint64_t trained = 0;
        if (built.ok())
            for (const auto& [name, tensor] : built.model->GetTrainableParameters()) trained += tensor.NumElements();
        // As for every graph on named pins, it says it did not count the batch's parts, and nothing else.
        std::string left_out;
        for (const std::string& what : estimate.not_counted) left_out += what + "; ";
        Check(estimate.available && estimate.trained_elements == trained && estimate.not_counted.size() == 1 &&
                  Has(left_out, "named parts"),
              form + ": the estimate counts the model's " + std::to_string(trained) + " trained numbers; not counted: " +
                  left_out + estimate.unavailable_reason);
    }
}

void TestCrossValidationRefuses() {
    std::cout << "cross-validation\n";
    const auto outcome = cyxwiz::RunCrossValidation(Compiled(runs::PairsGraph("softmax", 1, 8)), nullptr, "", 1, 8, {});
    Check(!outcome.ok && Has(outcome.error, "paired speech") && Has(outcome.error, "train it with Train and its Data Split"),
          "it refuses in words: " + outcome.error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_matching_pairs_model")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path root =
        fs::temp_directory_path() / ("cyxwiz_matching_pairs_model_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry entry = runs::WritePairs(root / "pairs");
        const runs::Registered registered("speech", entry);
        TestNoDecay(entry, root);
        TestOneUpload(entry);
        TestLengths();
        TestGradients(entry);
        TestHeldAndKept(entry, root);
        TestFrozen(entry, root);
        TestValidationEverySecondEpoch(entry, root);
        TestLocalDebug();
        TestSummaryAndEstimate();
        TestCrossValidationRefuses();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(root, ignored);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::printf("test_matching_pairs_model: %lld ms\n", static_cast<long long>(ms));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
