// The resume oracle (TOFIX242 2.6g, TRN-06 / TRN-19 / TRN-20, D6-15): a run
// resumed from a checkpoint is the run that was never stopped.
//
// 1. Against PyTorch (fixtures/resume_pytorch.json,
//    reference/generate_resume_fixtures.py): a Linear(4, 3) over a fixed
//    gradient stream, 4 epochs of 3 steps, Adam with ReduceLROnPlateau (each
//    epoch, on a fixed validation loss) and SGD with momentum and OneCycleLR
//    (each step). The Engine runs it through its optimizers and the
//    TrainingSchedulerController, saves a checkpoint v2 at the end of every
//    epoch k = 1..3 (SaveTrainingCheckpoint), restores each into a new model,
//    optimizer and controller (OpenCheckpoint, LoadTrainingState) and goes on.
//    The state at k (the moments, the step counts, the velocity, the
//    scheduler's step, rate, best and bad epochs) and every later step's
//    parameters and rate are torch's after its own load_state_dict, within
//    the optimizer fixture's float32 tolerance; the resumed run is the
//    Engine's straight run bit for bit on the CPU.
// 2. Engine against Engine, every kind of data the executor trains (tabular,
//    text, series, image, audio, paired speech on named pins (a speaker
//    classifier, and a durations model on a padded target), sparse, a
//    causal LM and a token tagger), each with what makes a resume hard for
//    it: dropout, image flips and audio noise, the speech set's fitted
//    vocabulary and speaker map, the real tokens a masked pass has counted,
//    class balancing, gradient accumulation over 2 batches with
//    a part window at the epoch's end, Adam, a per-step (one-cycle) and a
//    per-epoch (plateau) schedule, early stopping with its best checkpoint.
//    A straight run of 4 epochs writes a resume checkpoint at every epoch
//    end and inside the epochs; a run resumed from each epoch end k = 1..3
//    and from one point inside epoch 2 trains the rest: every later batch's
//    running loss and accuracy, the epochs' figures, the final weights (after
//    the best is put back), the restored best's epoch and the terminal status
//    are the straight run's. Bit for bit on the CPU; on a GPU within the
//    exactness promise's tolerance (atol 1e-6, rtol 1e-5), the worst printed
//    per backend.
#include "training_oracle_test.h"
#include "../paired_speech_graph_test_util.h"
#include "../role_transform_test_util.h"
#include "train_oracle_support.h"
#include "../../src/core/audio_manifest.h"
#include "../../src/core/audio_clip_policy.h"
#include "../../src/core/arrow_dataset.h"
#include "../../src/core/audio_dataset_batcher.h"
#include "../../src/core/audio_features.h"
#include "../../src/core/data_registry.h"
#include "../../src/core/debug_run_paths.h"
#include "../../src/core/executable_model.h"
#include "../../src/core/graph_compiler.h"
#include "../../src/core/graph_compiler_dataset_hooks.h"
#include "../../src/core/image_dataset_batcher.h"
#include "../../src/core/loss_node_types.h"
#include "../../src/core/paired_speech_text.h"
#include "../../src/core/pipeline_executor.h"
#include "../../src/core/prepared_image_set.h"
#include "../../src/core/sample_split.h"
#include "../../src/core/sequence_arrow_batcher.h"
#include "../../src/core/sequence_length_readers.h"
#include "../../src/core/speech_batcher.h"
#include "../../src/core/training_batcher_setup.h"
#include "../../src/core/training_checkpoint.h"
#include "../../src/core/training_executor.h"
#include "../../src/core/training_scheduler_controller.h"

#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequential.h>

#include <arrow/api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

fs::path FixtureRoot() {
    return fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures";
}
fs::path ModelDir() { return FixtureRoot() / "data_parity"; }

json LoadJson(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(path.string() + " is not readable");
    return json::parse(in);
}

constexpr int kEpochs = 4;
constexpr int kLoaderSeed = 11;
bool Cpu() { return cyxwiz::test::TrainingTestDevice().name == "cpu"; }
// A scratch folder of this test's own device: ctest may run the CPU and a GPU
// variant at once, and each clears its folder first.
fs::path WorkFolder(const std::string& part) {
    return fs::temp_directory_path() /
           ("cyxwiz_oracle_resume_" + cyxwiz::test::TrainingTestDevice().name + (part.empty() ? "" : "_" + part));
}

// How far apart two runs' values are: none differ (bitwise), or the worst
// in tolerances of atol + rtol * |expected|.
struct Gap {
    double atol = 1e-6, rtol = 1e-5;
    size_t compared = 0, differ = 0, missing = 0;
    double worst = 0.0;
    std::string where{};
    void Add(double got, double want, const std::string& what) {
        ++compared;
        if (got == want) return;
        ++differ;
        const double excess = std::abs(got - want) / (atol + rtol * std::abs(want));
        if (!(excess <= worst)) {
            worst = excess;
            where = what;
        }
    }
    void Add(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
        if (got.size() != want.size()) {
            ++missing;
            return;
        }
        for (size_t i = 0; i < want.size(); ++i) Add(got[i], want[i], what + "[" + std::to_string(i) + "]");
    }
    std::string Text() const {
        return std::to_string(compared) + " values, " + std::to_string(differ) + " differ" +
               (differ ? ", worst " + std::to_string(worst) + " tolerances at " + where : std::string()) +
               (missing ? ", " + std::to_string(missing) + " missing" : std::string());
    }
};

std::vector<float> Floats(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

// ------------------------------------------------------- 1. against PyTorch --

std::string FixtureName(const std::string& engine_name) {
    return engine_name.size() >= 4 && engine_name.compare(engine_name.size() - 4, 4, "bias") == 0 ? "bias" : "weight";
}

struct TorchStep {
    std::map<std::string, std::vector<float>> parameters;
    double learning_rate = 0.0;
};

void RunPyTorchResume(const fs::path& work) {
    const json f = LoadJson(FixtureRoot() / "resume_pytorch.json");
    std::cout << "PyTorch " << f.at("torch_version").get<std::string>() << ": " << f.at("epochs").get<int>()
              << " epochs of " << f.at("steps_per_epoch").get<int>() << " steps\n";
    const int epochs = f.at("epochs").get<int>();
    const int per_epoch = f.at("steps_per_epoch").get<int>();
    const auto validation = f.at("validation_losses").get<std::vector<float>>();
    const double atol = f.at("tolerance").at("atol").get<double>();
    const double rtol = f.at("tolerance").at("rtol").get<double>();
    const auto tensors_of = [](cyxwiz::IExecutableModel& model, const json& values) {
        std::map<std::string, cyxwiz::Tensor> out;
        for (const auto& [name, tensor] : model.GetParameters()) {
            const auto v = values.at(FixtureName(name)).get<std::vector<float>>();
            out[name] = cyxwiz::Tensor(tensor.Shape(), v.data(), cyxwiz::DataType::Float32);
        }
        return out;
    };
    const auto make_model = [] {
        auto layers = std::make_shared<cyxwiz::SequentialModel>();
        layers->Add<cyxwiz::LinearModule>(4, 3);
        return std::make_shared<cyxwiz::SequentialExecutableModel>(layers);
    };
    for (const auto& c : f.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const auto& h = c.at("hyperparameters");
        const auto& s = c.at("scheduler_parameters");
        const bool plateau = c.at("scheduler").get<std::string>() == "ReduceLROnPlateau";
        const auto make_optimizer = [&]() -> std::unique_ptr<cyxwiz::Optimizer> {
            if (c.at("optimizer").get<std::string>() == "adam")
                return std::make_unique<cyxwiz::AdamOptimizer>(h.at("learning_rate").get<double>(), h.at("beta1").get<double>(),
                                                               h.at("beta2").get<double>(), h.at("epsilon").get<double>());
            return std::make_unique<cyxwiz::SGDOptimizer>(h.at("learning_rate").get<double>(), h.at("momentum").get<double>());
        };
        const auto spec = [&]() -> cyxwiz::TrainingSchedulerSpec {
            if (plateau) {
                cyxwiz::ReduceLROnPlateauSchedulerSpec p;
                p.mode = "min";
                p.factor = s.at("factor").get<double>();
                p.patience = s.at("patience").get<int>();
                p.threshold = s.at("threshold").get<double>();
                p.min_lr = s.at("min_lr").get<double>();
                return p;
            }
            cyxwiz::OneCycleLRSchedulerSpec o;
            o.max_lr = s.at("max_lr").get<double>();
            o.total_steps = s.at("total_steps").get<int>();
            o.pct_start = s.at("pct_start").get<double>();
            o.div_factor = s.at("div_factor").get<double>();
            o.final_div_factor = s.at("final_div_factor").get<double>();
            return o;
        };
        // Epochs first_epoch .. epochs; a checkpoint at each epoch end below
        // the last when `save` is set.
        const auto run = [&](cyxwiz::IExecutableModel& model, cyxwiz::Optimizer& optimizer,
                             cyxwiz::TrainingSchedulerController& controller, int first_epoch, bool save) {
            std::vector<TorchStep> steps;
            std::string error;
            for (int epoch = first_epoch; epoch <= epochs; ++epoch) {
                for (int b = 0; b < per_epoch; ++b) {
                    const int index = (epoch - 1) * per_epoch + b;
                    auto parameters = model.GetParameters();
                    optimizer.ZeroGrad();
                    optimizer.Step(parameters, tensors_of(model, f.at("gradients").at(index)));
                    model.SetParameters(parameters);
                    const auto advanced = controller.OnOptimizerStep();
                    if (!advanced.ok) Check(false, name + ": the scheduler steps: " + advanced.error);
                    TorchStep step;
                    for (const auto& [pname, tensor] : model.GetParameters()) step.parameters[pname] = Floats(tensor);
                    step.learning_rate = optimizer.GetLearningRate();
                    steps.push_back(step);
                }
                const auto ended = controller.OnEpochCompleted(validation.at(static_cast<size_t>(epoch - 1)));
                if (!ended.ok) Check(false, name + ": the scheduler ends the epoch: " + ended.error);
                steps.back().learning_rate = optimizer.GetLearningRate();
                if (save && epoch < epochs) {
                    cyxwiz::TrainingCheckpointState state;
                    state.identity.run_id = "resume-pytorch-" + name;
                    state.runtime.completed_epoch = epoch;
                    cyxwiz::TrainingSchedulerResumeState scheduler;
                    const bool exported = controller.ExportResumeState(scheduler, error);
                    state.scheduler = scheduler;
                    if (!exported || !cyxwiz::SaveTrainingCheckpoint(work / ("pytorch_" + name) /
                                                                         cyxwiz::TrainingResumeCheckpointName(epoch + 1, 0),
                                                                     cyxwiz::CheckpointKind::Resume, model, optimizer,
                                                                     state, error))
                        Check(false, name + ": the checkpoint after epoch " + std::to_string(epoch) + " saves: " + error);
                }
            }
            return steps;
        };
        // The torch steps of a run (the straight run's, or a resume's).
        const auto torch_steps = [&](const json& steps) {
            std::vector<TorchStep> out;
            for (const auto& step : steps) {
                TorchStep t;
                for (const auto& [pname, v] : step.at("parameters").items()) t.parameters[pname] = v.get<std::vector<float>>();
                t.learning_rate = step.value("learning_rate_after_epoch", step.at("learning_rate").get<double>());
                out.push_back(t);
            }
            return out;
        };
        const auto against_torch = [&](const std::vector<TorchStep>& engine, const std::vector<TorchStep>& torch,
                                       Gap& gap) {
            if (engine.size() != torch.size()) {
                ++gap.missing;
                return;
            }
            for (size_t i = 0; i < torch.size(); ++i) {
                for (const auto& [pname, values] : engine[i].parameters)
                    gap.Add(values, torch[i].parameters.at(FixtureName(pname)), "step " + std::to_string(i + 1) + " " + pname);
                gap.Add(engine[i].learning_rate, torch[i].learning_rate, "step " + std::to_string(i + 1) + " rate");
            }
        };

        std::string error;
        auto model = make_model();
        model->SetParameters(tensors_of(*model, f.at("initial_parameters")));
        auto optimizer = make_optimizer();
        cyxwiz::TrainingSchedulerController controller(spec());
        Check(controller.Attach(*optimizer, std::nullopt, error), name + ": the scheduler attaches: " + error);
        const auto straight = run(*model, *optimizer, controller, 1, true);
        Gap straight_gap{atol, rtol};
        against_torch(straight, torch_steps(c.at("straight")), straight_gap);
        Check(straight_gap.missing == 0 && straight_gap.worst <= 1.0,
              name + ": the straight run is torch's (" + straight_gap.Text() + ")");

        for (const auto& resume : c.at("resumes")) {
            const int k = resume.at("after_epoch").get<int>();
            const std::string at = name + " resumed after epoch " + std::to_string(k);
            auto restored = make_model();
            auto restored_optimizer = make_optimizer();
            cyxwiz::TrainingCheckpointState state;
            const auto view = cyxwiz::OpenCheckpoint(
                work / ("pytorch_" + name) / cyxwiz::TrainingResumeCheckpointName(k + 1, 0), error);
            const bool loaded = view && view->LoadTrainingState(*restored, *restored_optimizer, state, error);
            cyxwiz::TrainingSchedulerController restored_controller(spec());
            Check(loaded && state.scheduler && restored_controller.Attach(*restored_optimizer, state.scheduler, error),
                  at + ": the checkpoint restores the model, the optimizer and the scheduler: " + error);
            if (!loaded || !state.scheduler) continue;

            // The state at k, against torch's state_dict at k.
            const json& want = resume.at("state");
            Gap state_gap{atol, rtol};
            cyxwiz::OptimizerState exported;
            if (!restored_optimizer->ExportState(exported, error)) Check(false, at + ": the optimizer exports: " + error);
            for (const auto& [pname, tensor] : restored->GetParameters()) {
                const json& expected = want.at("optimizer").at(FixtureName(pname));
                state_gap.Add(Floats(tensor), want.at("parameters").at(FixtureName(pname)).get<std::vector<float>>(),
                              pname);
                for (const auto& [torch_key, engine_key] : std::vector<std::pair<std::string, std::string>>{
                         {"exp_avg", "first_moment/"}, {"exp_avg_sq", "second_moment/"}, {"momentum_buffer", "velocity/"}}) {
                    if (!expected.contains(torch_key)) continue;
                    const auto it = exported.tensors.find(engine_key + pname);
                    if (it == exported.tensors.end()) {
                        ++state_gap.missing;
                        continue;
                    }
                    state_gap.Add(Floats(it->second), expected.at(torch_key).get<std::vector<float>>(),
                                  torch_key + " " + pname);
                }
                if (expected.contains("step"))
                    state_gap.Add(exported.step_count, expected.at("step").get<int>(), "step " + pname);
            }
            const json& sched = want.at("scheduler");
            const auto& backend = state.scheduler->scheduler_state;
            state_gap.Add(backend.last_step, sched.at("last_epoch").get<int>(), "scheduler step");
            state_gap.Add(backend.current_learning_rate, sched.at("last_lr").at(0).get<double>(), "scheduler rate");
            state_gap.Add(restored_optimizer->GetLearningRate(), want.at("learning_rate").get<double>(), "optimizer rate");
            if (plateau) {
                const auto value = [&](const char* key) {
                    const auto it = backend.values.find(key);
                    return it == backend.values.end() ? std::nan("") : it->second;
                };
                state_gap.Add(value("best_metric"), sched.at("best").get<double>(), "plateau best");
                state_gap.Add(value("num_bad_epochs"), sched.at("num_bad_epochs").get<int>(), "plateau bad epochs");
                // torch's cooldown_counter: 0 (no cooldown; the Engine's plateau has none)
                state_gap.Add(0.0, sched.at("cooldown_counter").get<int>(), "plateau cooldown");
            }
            Check(state_gap.missing == 0 && state_gap.worst <= 1.0,
                  at + ": the state at the checkpoint is torch's state_dict (" + state_gap.Text() + ")");

            const auto continued = run(*restored, *restored_optimizer, restored_controller, k + 1, false);
            Gap torch_gap{atol, rtol};
            against_torch(continued, torch_steps(resume.at("steps")), torch_gap);
            Check(torch_gap.missing == 0 && torch_gap.worst <= 1.0,
                  at + ": every later step is torch's after load_state_dict (" + torch_gap.Text() + ")");
            Gap self_gap;
            const std::vector<TorchStep> rest(straight.begin() + static_cast<std::ptrdiff_t>(k * per_epoch), straight.end());
            if (rest.size() != continued.size()) ++self_gap.missing;
            for (size_t i = 0; i < std::min(rest.size(), continued.size()); ++i) {
                for (const auto& [pname, values] : continued[i].parameters)
                    self_gap.Add(values, rest[i].parameters.at(pname), "step " + std::to_string(i + 1) + " " + pname);
                self_gap.Add(continued[i].learning_rate, rest[i].learning_rate, "step " + std::to_string(i + 1) + " rate");
            }
            Check(self_gap.missing == 0 && (Cpu() ? self_gap.differ == 0 : self_gap.worst <= 1.0),
                  at + ": the resumed run is the Engine's straight run (" + self_gap.Text() + ")");
            std::printf("    %-26s after epoch %d: state %.3g, later steps %.3g tolerances vs torch; %zu of %zu values "
                        "differ from the straight run\n",
                        name.c_str(), k, state_gap.worst, torch_gap.worst, self_gap.differ, self_gap.compared);
        }
    }
}

// ------------------------------------------------- 2. Engine against Engine --

using MakeRun = std::function<cyxwiz::RunBatchers(const cyxwiz::TrainingConfiguration&)>;

struct RunRecord {
    std::map<std::pair<int, int>, std::pair<float, float>> batches;  // (epoch, batch) -> running loss, accuracy
    cyxwiz::TrainingMetrics metrics;
    std::map<std::string, std::vector<float>> weights;
};

RunRecord TrainRun(const cyxwiz::TrainingConfiguration& config, const MakeRun& make, const fs::path& run_folder,
                   const fs::path& resume_from, int every_steps) {
    RunRecord out;
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::TrainingExecutor executor(config, make(config));
    if (resume_from.empty()) {
        executor.SetRunFolder(run_folder);
        executor.EnableResumeCheckpoints({"resume-oracle"}, 1000, every_steps);
    } else {
        executor.SetResumeFrom(resume_from);
    }
    try {
        executor.Train(config.epochs, config.batch_size, [&](int epoch, int batch, int, float loss, float accuracy) {
            out.batches[{epoch, batch}] = {loss, accuracy};
        });
    } catch (const std::exception&) {
        // A failed run records why (its metrics)
    }
    out.metrics = executor.GetMetrics();
    if (cyxwiz::IExecutableModel* model = executor.GetExecutableModel())
        for (const auto& [name, tensor] : model->GetParameters()) out.weights[name] = Floats(tensor);
    return out;
}

// A resume point's own run folder: the straight run's checkpoints up to the
// point (its resume checkpoint and the bests of the epochs before it), so the
// resumed run writes its own later bests.
fs::path ResumeFolder(const fs::path& straight, const fs::path& target, const std::string& checkpoint,
                      int completed_epoch) {
    fs::remove_all(target);
    fs::create_directories(target);
    for (const auto& entry : fs::directory_iterator(straight)) {
        const std::string name = entry.path().filename().string();
        const bool best = name.rfind("best-", 0) == 0 && std::stoi(name.substr(5)) <= completed_epoch;
        if (name == checkpoint || best) fs::copy(entry.path(), target / name, fs::copy_options::recursive);
    }
    return target / checkpoint;
}

void CheckKindResumes(const std::string& kind, cyxwiz::TrainingConfiguration config, const MakeRun& make) {
    std::string slug;
    for (const char c : kind) slug.push_back(std::isalnum(static_cast<unsigned char>(c)) ? c : '_');
    const fs::path work = WorkFolder(slug);
    fs::remove_all(work);
    config.epochs = kEpochs;
    config.log_interval = 1;  // every batch's running loss and accuracy
    config.validation_freq = 1;
    config.model_seed = 13;
    config.dataloader_seed = kLoaderSeed;
    config.num_workers = 0;
    config.save_best_checkpoint = true;
    config.initialize_from_weights_file.clear();
    config.checkpoint_dir = (work / "checkpoints").string();
    // A checkpoint every 2 optimizer steps: inside every epoch of 4 steps or more.
    const RunRecord straight = TrainRun(config, make, work / "straight", {}, 2);
    const auto& s = straight.metrics;
    Check(s.terminal_status == "completed" || s.terminal_status == "early_stopped",
          kind + ": the straight run trains (" + s.terminal_status + ": " + s.terminal_reason + ", " +
              std::to_string(s.last_executed_epoch) + " epochs, best epoch " +
              std::to_string(s.restored_checkpoint_epoch) + ")");
    // The points: every epoch end the run went past, and the first point inside epoch 2.
    std::vector<std::pair<std::string, int>> points;  // checkpoint folder, the epoch it completed
    for (int k = 1; k < std::min(kEpochs, s.last_executed_epoch); ++k)
        points.push_back({cyxwiz::TrainingResumeCheckpointName(k + 1, 0), k});
    std::string inside;
    for (const auto& entry : fs::directory_iterator(work / "straight")) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("resume-0002-", 0) == 0 && name != cyxwiz::TrainingResumeCheckpointName(2, 0) &&
            (inside.empty() || name < inside))
            inside = name;
    }
    Check(!inside.empty(), kind + ": the straight run kept a checkpoint inside epoch 2");
    if (!inside.empty()) points.push_back({inside, 1});
    for (const auto& [checkpoint, completed] : points) {
        const int next_batch = std::stoi(checkpoint.substr(12));
        const fs::path from =
            ResumeFolder(work / "straight", work / ("from_" + checkpoint), checkpoint, completed);
        if (!fs::exists(from / "manifest.json")) {
            Check(false, kind + ": the straight run kept " + checkpoint);
            continue;
        }
        const RunRecord resumed = TrainRun(config, make, {}, from, 0);
        const auto& r = resumed.metrics;
        Gap gap;
        for (const auto& [key, value] : straight.batches) {
            const bool after = key.first > completed + 1 || (key.first == completed + 1 && key.second > next_batch);
            if (!after) continue;
            const auto it = resumed.batches.find(key);
            if (it == resumed.batches.end()) {
                ++gap.missing;
                continue;
            }
            const std::string at = "epoch " + std::to_string(key.first) + " batch " + std::to_string(key.second);
            gap.Add(it->second.first, value.first, at + " running loss");
            gap.Add(it->second.second, value.second, at + " running accuracy");
        }
        gap.Add(r.loss_history, s.loss_history, "loss of epoch");
        gap.Add(r.accuracy_history, s.accuracy_history, "accuracy of epoch");
        gap.Add(r.mae_history, s.mae_history, "MAE of epoch");
        gap.Add(r.rmse_history, s.rmse_history, "RMSE of epoch");
        gap.Add(r.val_loss_history, s.val_loss_history, "validation loss of epoch");
        gap.Add(r.val_accuracy_history, s.val_accuracy_history, "validation accuracy of epoch");
        for (const auto& [name, values] : straight.weights) {
            const auto it = resumed.weights.find(name);
            if (it == resumed.weights.end()) ++gap.missing;
            else gap.Add(it->second, values, name);
        }
        const std::string where = kind + " resumed from " + checkpoint;
        Check(r.terminal_status == s.terminal_status && r.terminal_reason == s.terminal_reason &&
                  r.restored_checkpoint_epoch == s.restored_checkpoint_epoch && r.resume_exact,
              where + ": the same end, best epoch " + std::to_string(r.restored_checkpoint_epoch) + " (" +
                  r.terminal_status + ": " + r.terminal_reason + "; straight " + s.terminal_status + ", best " +
                  std::to_string(s.restored_checkpoint_epoch) + ")" + (r.resume_exact ? "" : ", not exact: " +
                  r.resume_not_exact_reason));
        Check(gap.missing == 0 && gap.compared > 0 && (Cpu() ? gap.differ == 0 : gap.worst <= 1.0),
              where + ": every later batch, every epoch's figures and the final weights are the straight run's (" +
                  gap.Text() + ")");
        std::printf("    %-22s %s: %zu values, %zu differ, worst %.3g tolerances\n", kind.c_str(), checkpoint.c_str(),
                    gap.compared, gap.differ, gap.worst);
    }
    fs::remove_all(work);
}

cyxwiz::TrainingConfiguration Compile(const cyxwiz::test::TrainGraph& graph, const std::string& kind) {
    cyxwiz::GraphCompiler compiler;
    cyxwiz::TrainingConfiguration config = compiler.Compile(graph.nodes, graph.links, true);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) std::cout << "    compile: " << issue.message << "\n";
    Check(config.is_valid, kind + ": the model compiles");
    return config;
}

// A model: Data -> layers -> loss, and the optimizer.
cyxwiz::test::TrainGraph Model(const std::vector<size_t>& shape, const std::string& dataset,
                               std::vector<std::pair<gui::NodeType, std::map<std::string, std::string>>> layers,
                               gui::NodeType loss_type, gui::NodeType optimizer,
                               std::map<std::string, std::string> optimizer_parameters) {
    cyxwiz::test::GraphBuilder g;
    const int data = g.Data(shape, dataset);
    std::vector<int> chain;
    int n = 0;
    for (auto& [type, params] : layers) chain.push_back(g.Add(type, "Layer" + std::to_string(++n), params));
    const int last = g.Chain(data, chain);
    const int loss = g.Add(loss_type, "Loss");
    const int step = g.Add(optimizer, "Optimizer", optimizer_parameters);
    g.Finish(data, last, loss, step);
    return g.Take();
}

void ShuffledSplit(cyxwiz::TrainingConfiguration& config) {
    config.has_data_split = true;
    config.shuffle = true;
    config.stratified = true;
    config.train_ratio = 0.7f;
    config.val_ratio = 0.15f;
    config.test_ratio = 0.15f;
}

// Tabular: 3 imbalanced classes in memory, dropout, class balancing, Adam with
// a one-cycle schedule, gradient accumulation over 2 batches (7 batches an
// epoch: a part window at its end), early stopping.
void RunTabular() {
    arrow::FloatBuilder x0, x1, x2;
    arrow::Int32Builder label;
    uint32_t state = 777u;
    const auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / 16777216.0f;
    };
    for (int i = 0; i < 64; ++i) {
        const int32_t cls = i % 8 == 0 ? 2 : (i % 3 == 0 ? 1 : 0);
        (void)x0.Append(next() + 0.6f * static_cast<float>(cls));
        (void)x1.Append(next() - 0.3f * static_cast<float>(cls));
        (void)x2.Append(next());
        (void)label.Append(cls);
    }
    std::shared_ptr<arrow::Array> a0, a1, a2, al;
    (void)x0.Finish(&a0);
    (void)x1.Finish(&a1);
    (void)x2.Finish(&a2);
    (void)label.Finish(&al);
    const auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                       arrow::field("x2", arrow::float32()), arrow::field("label", arrow::int32())});
    const auto dataset =
        std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(schema, {a0, a1, a2, al}, 64), "oracle_resume_rows");
    auto config = Compile(Model({3}, "oracle_resume_rows",
                                {{gui::NodeType::Dense, {{"units", "12"}}},
                                 {gui::NodeType::Dropout, {{"rate", "0.2"}}},
                                 {gui::NodeType::ReLU, {}},
                                 {gui::NodeType::Dense, {{"units", "3"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.02"}}),
                          "tabular");
    if (!config.is_valid) return;
    config.dataset_name = "oracle_resume_rows";
    ShuffledSplit(config);
    config.balance_classes = true;
    config.balance_mode = "oversample";
    config.balance_target = "max";
    config.grad_accum_steps = 2;
    config.lr_schedule = "one_cycle";
    config.warmup_ratio = 0.3f;
    config.early_stopping_patience = 2;
    config.batch_size = 12;  // 78 balanced rows: 7 batches, the last window of 1
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = "label";
    config.dataset_roles.train = {"oracle_resume_rows", "label", 1, true};
    CheckKindResumes("tabular", config, [dataset](const cyxwiz::TrainingConfiguration&) {
        return cyxwiz::RunBatchers::Table(dataset, "label");
    });
}

// Series: windows of a CSV (TimeSeriesWindow, TimeSeriesSplit), a regression
// with dropout, SGD with momentum and a plateau schedule each epoch.
void RunSeries() {
    const json f = LoadJson(FixtureRoot() / "data_parity_series.json");
    json j;
    j["nodes"] = json::array(
        {{{"id", 1}, {"type", "DataInput"}, {"name", "Readings"},
          {"parameters", {{"source_type", "file"}, {"file_path", (ModelDir() / "series.csv").string()}, {"type", "csv"},
                          {"has_header", "true"}, {"delimiter", ","}, {"force_disk_backed", "false"}}}},
         {{"id", 2}, {"type", "TimeSeriesWindow"}, {"name", "Windows"}, {"parameters", f.at("window")}},
         {{"id", 3}, {"type", "TimeSeriesSplit"}, {"name", "Split"}, {"parameters", f.at("split")}}});
    j["links"] = json::array({{{"start_node", 1}, {"end_node", 2}}, {{"start_node", 2}, {"end_node", 3}}});
    cyxwiz::PipelineExecutor pipeline;
    Check(pipeline.ExecutePipeline(j.dump()), "series: the pipeline windows the CSV: " + pipeline.GetLastError());
    const auto windows = cyxwiz::DataRegistry::Instance().GetArrowDataset(pipeline.NodeResults().at(3));
    if (!windows) return;
    auto config = Compile(Model({8}, "oracle_resume_series",
                                {{gui::NodeType::Dense, {{"units", "6"}}},
                                 {gui::NodeType::Dropout, {{"rate", "0.1"}}},
                                 {gui::NodeType::Dense, {{"units", "1"}}}},
                                gui::NodeType::MSELoss, gui::NodeType::SGD,
                                {{"learning_rate", "0.0005"}, {"momentum", "0.9"}}),
                          "series");
    if (!config.is_valid) return;
    config.is_time_series = true;
    config.has_data_split = true;
    config.shuffle = true;
    config.batch_size = 3;
    cyxwiz::ReduceLROnPlateauSchedulerSpec plateau;
    plateau.factor = 0.5;
    plateau.patience = 0;
    config.scheduler = plateau;
    CheckKindResumes("series (regression)", config, [windows](const cyxwiz::TrainingConfiguration& c) {
        return cyxwiz::RunBatchers::Roles(
            cyxwiz::TakeRoleBatchers(cyxwiz::BuildArrowTrainingBatchers(c, windows, "y", c.batch_size)));
    });
}

// Text: a TextTokenizer's token ids, an embedding, dropout, Dense.
void RunText() {
    const json f = LoadJson(FixtureRoot() / "data_parity_text.json");
    json j;
    j["nodes"] = json::array(
        {{{"id", 1}, {"type", "DataInput"}, {"name", "Reviews"},
          {"parameters", {{"source_type", "file"}, {"file_path", (ModelDir() / "text.csv").string()}, {"type", "csv"},
                          {"has_header", "true"}, {"delimiter", ","}, {"label_column", "label"},
                          {"force_disk_backed", "false"}}}},
         {{"id", 2}, {"type", "TextTokenizer"}, {"name", "Tokens"}, {"parameters", f.at("tokenizer")}}});
    j["links"] = json::array({{{"start_node", 1}, {"end_node", 2}}});
    j["training_split"] = f.at("training_split");
    cyxwiz::PipelineExecutor pipeline;
    Check(pipeline.ExecutePipeline(j.dump()), "text: the pipeline tokenizes the CSV: " + pipeline.GetLastError());
    const auto tokens = cyxwiz::DataRegistry::Instance().GetArrowDataset(pipeline.NodeResults().at(2));
    if (!tokens) return;
    auto config = Compile(Model({6}, "oracle_resume_text",
                                {{gui::NodeType::Embedding, {{"num_embeddings", "12"}, {"embedding_dim", "3"}}},
                                 {gui::NodeType::Flatten, {}},
                                 {gui::NodeType::Dropout, {{"rate", "0.25"}}},
                                 {gui::NodeType::Dense, {{"units", "3"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.05"}}),
                          "text");
    if (!config.is_valid) return;
    ShuffledSplit(config);
    config.batch_size = 4;
    config.early_stopping_patience = 2;  // its best is early: the run stops early and puts it back
    CheckKindResumes("text", config, [tokens](const cyxwiz::TrainingConfiguration& c) {
        return cyxwiz::RunBatchers::Roles(
            cyxwiz::TakeRoleBatchers(cyxwiz::BuildArrowTrainingBatchers(c, tokens, "y", c.batch_size)));
    });
}

cyxwiz::SampleSplitSettings SplitOf(const json& f) {
    const json& s = f.at("split");
    return {s.at("train").get<float>(), s.at("val").get<float>(), s.at("test").get<float>(),
            s.at("stratified").get<bool>(), s.at("seed").get<uint32_t>()};
}

// Images: the class folders at 4 x 4 with a random horizontal flip, dropout.
void RunImage() {
    const json f = LoadJson(FixtureRoot() / "data_parity_image.json");
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = (ModelDir() / "images").string();
    entry.layout = 0;
    entry.num_images = f.at("rows").get<int>();
    entry.num_classes = f.at("classes").get<int>();
    cyxwiz::ImagePreprocessingConfig preprocessing;
    preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    preprocessing.target_width = f.at("size").get<int>();
    preprocessing.target_height = f.at("size").get<int>();
    const auto prepared = cyxwiz::PrepareImageSet(entry, cyxwiz::PreparedImageSpecFrom(preprocessing));
    Check(prepared.set != nullptr, "image: the set is prepared");
    if (!prepared.set) return;
    auto config = Compile(Model({4, 4, 3}, "oracle_resume_image",
                                {{gui::NodeType::Flatten, {}},
                                 {gui::NodeType::Dropout, {{"rate", "0.2"}}},
                                 {gui::NodeType::Dense, {{"units", "2"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.05"}}),
                          "image");
    if (!config.is_valid) return;
    config.batch_size = 1;
    const auto set = prepared.set;
    const auto split = SplitOf(f);
    CheckKindResumes("image", config, [set, split](const cyxwiz::TrainingConfiguration& c) {
        auto shared = std::make_shared<cyxwiz::ImageDatasetBatcher>(set, c.batch_size, split, true, kLoaderSeed);
        shared->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        cyxwiz::image::ImageOp flip;
        flip.kind = cyxwiz::image::ImageOpKind::HorizontalFlip;
        flip.probability = 0.5f;
        cyxwiz::image::ImageAugmentation transforms;
        transforms.ops.push_back(flip);
        shared->SetImageTransforms(transforms);
        return cyxwiz::RunBatchers::Roles(cyxwiz::RoleBatchers{shared, shared, shared});
    });
}

// Audio: the class folders' spectrograms with the Audio Augmentation on (gain,
// noise, frequency and time masks, each on every Train clip).
void RunAudio() {
    const json f = LoadJson(FixtureRoot() / "data_parity_audio.json");
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = (ModelDir() / "audio").string();
    entry.labeled_subdirs = true;
    entry.target_sr = f.at("sample_rate").get<int>();
    entry.max_duration = f.at("seconds").get<float>();
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::AudioPreprocessingConfig preprocessing;
    preprocessing.has_feature_node = true;
    preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    preprocessing.spec.n_fft = f.at("n_fft").get<int>();
    preprocessing.spec.hop_length = f.at("hop").get<int>();
    preprocessing.has_augmentation = true;
    preprocessing.augmentation.gain_probability = 1.0f;
    preprocessing.augmentation.noise_probability = 1.0f;
    preprocessing.augmentation.freq_mask_probability = 1.0f;
    preprocessing.augmentation.time_mask_probability = 1.0f;
    preprocessing.augmentation.time_mask_frames = 5;
    auto config = Compile(Model({63, 33}, "oracle_resume_audio",
                                {{gui::NodeType::Flatten, {}}, {gui::NodeType::Dense, {{"units", "2"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.005"}}),
                          "audio");
    if (!config.is_valid) return;
    config.batch_size = 1;
    const auto split = SplitOf(f);
    CheckKindResumes("audio", config, [entry, preprocessing, split](const cyxwiz::TrainingConfiguration& c) {
        auto shared = std::make_shared<cyxwiz::AudioDatasetBatcher>(entry, preprocessing, c.batch_size, split, true,
                                                                    kLoaderSeed);
        shared->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        return cyxwiz::RunBatchers::Roles(cyxwiz::RoleBatchers{shared, shared, shared});
    });
}

// Audio clips cut by the Data Input's clip mode: a random window of each
// recording, drawn again each epoch from the epoch's seed and the row (a
// Flatten -> Dense on the window's frames), and whole clips, each batch as
// long as its longest, a GRU reading each clip's own frames.
void RunAudioClips() {
    const json f = LoadJson(FixtureRoot() / "data_parity_audio.json");
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = (ModelDir() / "audio").string();
    entry.labeled_subdirs = true;
    entry.target_sr = f.at("sample_rate").get<int>();
    entry.max_duration = 0.15f;  // 1200 samples: shorter than four of the six recordings
    entry.clip_mode = cyxwiz::AudioClipMode::Random;
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::AudioPreprocessingConfig preprocessing;
    preprocessing.has_feature_node = true;
    preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    preprocessing.spec.n_fft = f.at("n_fft").get<int>();
    preprocessing.spec.hop_length = f.at("hop").get<int>();
    const auto runs = [](cyxwiz::DataRegistry::AudioDatasetEntry clips, cyxwiz::AudioPreprocessingConfig features,
                         cyxwiz::SampleSplitSettings split) {
        return [clips, features, split](const cyxwiz::TrainingConfiguration& c) {
            auto shared = std::make_shared<cyxwiz::AudioDatasetBatcher>(clips, features, c.batch_size, split, true,
                                                                        kLoaderSeed);
            shared->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
            return cyxwiz::RunBatchers::Roles(cyxwiz::RoleBatchers{shared, shared, shared});
        };
    };
    auto random = Compile(Model({38, 33}, "oracle_resume_audio_random",
                                {{gui::NodeType::Flatten, {}}, {gui::NodeType::Dense, {{"units", "2"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.005"}}),
                          "audio, a random window");
    if (random.is_valid) {
        random.batch_size = 1;
        CheckKindResumes("audio, a random window", random, runs(entry, preprocessing, SplitOf(f)));
    }

    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    auto whole = Compile(Model({63, 33}, "oracle_resume_audio_whole",
                               {{gui::NodeType::GRU, {{"hidden_size", "4"}}}, {gui::NodeType::Dense, {{"units", "2"}}}},
                               gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.005"}}),
                         "audio, whole clips");
    if (!whole.is_valid) return;
    // As the compiler makes an audio graph's run: the clips' frames.
    whole.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    whole.audio_preprocessing = preprocessing;
    whole.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    // Five Train clips in batches of 2 (2, 2, 1): each batch padded to its
    // longest, and a checkpoint inside every epoch (after its second step).
    whole.batch_size = 2;
    const auto reads = cyxwiz::LayersReadingSequenceLengths(whole);
    Check(!reads.empty() && reads.front(), "audio, whole clips: the GRU reads each clip's own frames");
    CheckKindResumes("audio, whole clips", whole, runs(entry, preprocessing, {0.84f, 0.16f, 0.0f, false, 7}));
}

// Paired speech (TOFIX251 251.13): the six fixture recordings with their
// texts and speakers (hum, tone) in a pipe file, through the speech batcher
// on a paired Data Loader's named pins: the acceptance graph (text ->
// Embedding -> pool, audio -> Mel -> pool, Concatenate -> Dense -> Cross
// Entropy on the speaker pin), shuffled batches of one. The resume reads the
// checkpoint's vocabulary and speaker map, and skips the epoch's batches by
// place. Then the same recordings with durations made with a Mel's settings,
// a durations model on them (TOFIX251 251.14: a masked MSE on log(1 +
// durations), the Mel unread): its epochs' MAE and RMSE count the real tokens
// before the stop, kept with the checkpoint.
void RunSpeech() {
    const fs::path work = WorkFolder("speech_set");
    fs::remove_all(work);
    fs::create_directories(work);
    // file, text, speaker
    const std::vector<std::array<const char*, 3>> rows = {
        {"hum/h0.wav", "a low hum", "hum"},    {"tone/t0.wav", "a high tone", "tone"},
        {"hum/h1.wav", "hum again", "hum"},    {"tone/t1.wav", "tone again", "tone"},
        {"hum/h2.wav", "the last hum", "hum"}, {"tone/t2.wav", "the last tone", "tone"}};
    {
        std::ofstream out(work / "metadata.csv", std::ios::binary);
        out << "file|text|speaker\n";
        for (const auto& [file, text, speaker] : rows) out << file << '|' << text << '|' << speaker << "\n";
    }
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = work / "metadata.csv";
    entry.folder_path = ModelDir() / "audio";
    entry.target_sr = LoadJson(FixtureRoot() / "data_parity_audio.json").at("sample_rate").get<int>();
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    entry.durations_mode = cyxwiz::AudioDurationsMode::Align;
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("oracle_resume_speech", entry);
    // The compiler reads a paired Data Input's category as the loaders give it.
    const cyxwiz::GraphCompilerDatasetHooks kept = cyxwiz::GetGraphCompilerDatasetHooks();
    cyxwiz::GraphCompilerDatasetHooks hooks = kept;
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    namespace paired = cyxwiz::test::paired_graph;
    paired::Acceptance a = paired::AcceptanceGraph(
        "speaker", {}, "64",
        paired::PairedBase({}, "oracle_resume_speech", {}, {{"batch_size", "1"}, {"shuffle", "true"}}));
    a.g.Node(a.adam).parameters["learning_rate"] = "0.005";
    cyxwiz::TrainingConfiguration config = paired::Compile(a.g);

    // The durations as the target (TOFIX251 251.14): text -> Embedding ->
    // Time Distributed 1, a masked MSE on log(1 + durations), the audio pin
    // to a Mel the model does not read; the durations made with its settings.
    paired::Graph timed = paired::DurationsGraph(
        {{gui::NodeType::MelSpectrogram, "Mel"}},
        paired::PairedBase({{"audio_durations", "column"}}, "oracle_resume_timed", {},
                           {{"batch_size", "1"}, {"shuffle", "true"}}, gui::NodeType::MSELoss));
    timed.Node(timed.loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    cyxwiz::AudioPreprocessingConfig mel;
    for (auto& node : timed.nodes) {
        if (node.type == gui::NodeType::MelSpectrogram) cyxwiz::ReadAudioFeatureNode(node, mel);
        if (node.type == gui::NodeType::Adam) node.parameters["learning_rate"] = "0.005";
    }
    const cyxwiz::audio::AudioFeatureSpec spec = cyxwiz::AudioFeatureSpecOf(mel, entry.target_sr);
    {
        std::ofstream out(work / "metadata_timed.csv", std::ios::binary);
        out << "file|text|speaker|durations\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& [file, text, speaker] = rows[i];
            const int64_t frames =
                cyxwiz::audio::FrameCount(spec, cyxwiz::RecordingSamples(entry.manifest->rows.at(i), entry.target_sr));
            const size_t characters = std::string(text).size();
            std::vector<int32_t> d(characters, static_cast<int32_t>(frames / static_cast<int64_t>(characters)));
            d.back() += static_cast<int32_t>(frames % static_cast<int64_t>(characters));
            out << file << '|' << text << '|' << speaker << '|' << cyxwiz::SpeechDurationsText(d) << "\n";
        }
    }
    cyxwiz::DataRegistry::AudioDatasetEntry timed_entry = entry;
    timed_entry.csv_path = work / "metadata_timed.csv";
    timed_entry.durations_mode = cyxwiz::AudioDurationsMode::Column;
    cyxwiz::LoadAudioManifest(timed_entry);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("oracle_resume_timed", timed_entry);
    cyxwiz::TrainingConfiguration timed_config = paired::Compile(timed);
    cyxwiz::SetGraphCompilerDatasetHooks(kept);

    // As the speech recipe finishes a run: the features' shape.
    const auto speech_runs = [](const cyxwiz::DataRegistry::AudioDatasetEntry& set) {
        return [set](const cyxwiz::TrainingConfiguration& c) {
            std::shared_ptr<cyxwiz::IBatcher> shared =
                cyxwiz::MakeSpeechTrainingBatcher(set, c, c.batch_size, cyxwiz::AudioTrainingSplit(c));
            return cyxwiz::RunBatchers::Roles(cyxwiz::RoleBatchers{shared, shared, shared});
        };
    };
    Check(!config.HasErrors() && config.HasFields(), "speech: the graph compiles: " + paired::ErrorsOf(config));
    if (!config.HasErrors()) {
        cyxwiz::ApplyAudioInputShape(
            cyxwiz::MakeSpeechTrainingBatcher(entry, config, config.batch_size, cyxwiz::AudioTrainingSplit(config))
                ->FeatureShape(),
            config);
        CheckKindResumes("speech", config, speech_runs(entry));
    }
    Check(!timed_config.HasErrors() && !timed_config.losses.empty() && timed_config.losses.front().target_part == "durations",
          "speech, durations: the graph compiles: " + paired::ErrorsOf(timed_config));
    if (!timed_config.HasErrors()) {
        cyxwiz::ApplyAudioInputShape(cyxwiz::MakeSpeechTrainingBatcher(timed_entry, timed_config, timed_config.batch_size,
                                                                       cyxwiz::AudioTrainingSplit(timed_config))
                                         ->FeatureShape(),
                                     timed_config);
        CheckKindResumes("speech, durations", timed_config, speech_runs(timed_entry));
    }
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("oracle_resume_timed");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("oracle_resume_speech");
    fs::remove_all(work);
}

// Sparse: TF-IDF rows (CSR) into a Dense head, class-balanced.
void RunSparse() {
    const json f = LoadJson(FixtureRoot() / "data_parity_sparse.json");
    json j;
    j["nodes"] = json::array(
        {{{"id", 1}, {"type", "DataInput"}, {"name", "Reviews"},
          {"parameters", {{"source_type", "file"}, {"file_path", (ModelDir() / "text.csv").string()}, {"type", "csv"},
                          {"has_header", "true"}, {"delimiter", ","}, {"label_column", "label"},
                          {"force_disk_backed", "false"}}}},
         {{"id", 2}, {"type", "TFIDFVectorizer"}, {"name", "Terms"}, {"parameters", f.at("vectorizer")}}});
    j["links"] = json::array({{{"start_node", 1}, {"end_node", 2}}});
    j["training_split"] = f.at("training_split");
    cyxwiz::PipelineExecutor pipeline;
    Check(pipeline.ExecutePipeline(j.dump()), "sparse: the pipeline vectorizes the CSV: " + pipeline.GetLastError());
    const auto features = cyxwiz::DataRegistry::Instance().GetSparseFeatureDataset(pipeline.NodeResults().at(2));
    if (!features) return;
    auto config = Compile(Model({10}, "oracle_resume_sparse", {{gui::NodeType::Dense, {{"units", "3"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.1"}}),
                          "sparse");
    if (!config.is_valid) return;
    ShuffledSplit(config);
    config.output_size = f.at("classes").get<size_t>();
    config.balance_classes = true;
    config.balance_mode = "oversample";
    config.balance_target = "max";
    config.batch_size = 4;
    config.early_stopping_patience = 2;
    CheckKindResumes("sparse", config, [features](const cyxwiz::TrainingConfiguration& c) {
        return cyxwiz::RunBatchers::Roles(
            cyxwiz::TakeRoleBatchers(cyxwiz::BuildSparseTrainingBatchers(c, features, c.batch_size)));
    });
}

// Token sequences: sentences with their entity tags, a causal LM over their
// tokens and a tagger (Embedding, dropout, a bidirectional LSTM, a Dense head
// per token).
std::shared_ptr<arrow::Table> Sentences() {
    const std::vector<std::pair<const char*, const char*>> rows = {
        {"John lives in Berlin", "B-PER O O B-LOC"},
        {"Mary works", "B-PER O"},
        {"Anna moved to Paris last year", "B-PER O O B-LOC O O"},
        {"Rome is old", "B-LOC O O"},
        {"Paul and Mary met in Rome", "B-PER O B-PER O O B-LOC"},
        {"Berlin sleeps", "B-LOC O"},
        {"Anna went to Berlin", "B-PER O O B-LOC"},
        {"Paul lives in Paris now", "B-PER O O B-LOC O"},
        {"Mary moved to Rome", "B-PER O O B-LOC"},
        {"Paris is old", "B-LOC O O"},
        {"John works in Rome now", "B-PER O O B-LOC O"},
        {"Anna sleeps", "B-PER O"},
    };
    arrow::StringBuilder tokens, tags;
    for (const auto& [t, g] : rows) {
        (void)tokens.Append(t);
        (void)tags.Append(g);
    }
    std::shared_ptr<arrow::Array> token_array, tag_array;
    (void)tokens.Finish(&token_array);
    (void)tags.Finish(&tag_array);
    return arrow::Table::Make(arrow::schema({arrow::field("tokens", arrow::utf8()), arrow::field("ner_tags", arrow::utf8())}),
                              {token_array, tag_array}, static_cast<int64_t>(rows.size()));
}

void RunSequences(bool causal) {
    const std::string kind = causal ? "causal LM" : "token tagger";
    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(Sentences(), "oracle_resume_sentences");
    auto config = Compile(Model({6}, "oracle_resume_sentences",
                                {{gui::NodeType::Embedding, {{"num_embeddings", "40"}, {"embedding_dim", "4"}}},
                                 {gui::NodeType::Dropout, {{"rate", "0.2"}}},
                                 {gui::NodeType::LSTM,
                                  {{"input_size", "4"}, {"hidden_size", "3"}, {"bidirectional", "true"},
                                   {"return_sequences", "true"}}},
                                 {gui::NodeType::TimeDistributed, {{"units", "3"}}}},
                                gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam, {{"learning_rate", "0.01"}}),
                          kind);
    if (!config.is_valid) return;
    config.dataset_name = "oracle_resume_sentences";
    config.batch_size = 2;
    config.train_ratio = causal ? 1.0f : 0.5f;
    config.val_ratio = causal ? 0.0f : 0.25f;
    config.test_ratio = causal ? 0.0f : 0.25f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = true;
    config.split_seed = 7;
    config.sequence_batch.enabled = true;
    config.sequence_batch.token_column = "tokens";
    config.sequence_batch.max_sequence_length = 6;
    if (causal) config.sequence_batch.create_causal_lm_targets = true;
    else config.sequence_batch.tag_column = "ner_tags";
    {
        // The batcher's vocabulary sizes the head (as the Engine's sequence setup does).
        auto probe = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, config.batch_size);
        Check(probe.success(), kind + ": the batcher builds: " + probe.error_message);
        if (!probe.success()) return;
        cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(probe, config);
    }
    CheckKindResumes(kind, config, [dataset](const cyxwiz::TrainingConfiguration& c) {
        auto built = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, c, c.batch_size);
        if (!built.success()) throw std::runtime_error(built.error_message);
        return cyxwiz::RunBatchers::Sequence(std::move(built.batcher), built.id_to_label);
    });
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_oracle_resume")) return 1;
    const fs::path work = WorkFolder("");
    fs::remove_all(work);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    for (const auto& part : std::vector<std::pair<const char*, std::function<void()>>>{
             {"PyTorch", [&] { RunPyTorchResume(work); }},
             {"tabular", RunTabular},
             {"series", RunSeries},
             {"text", RunText},
             {"image", RunImage},
             {"audio", RunAudio},
             {"audio clips", RunAudioClips},
             {"speech", RunSpeech},
             {"sparse", RunSparse},
             {"causal LM", [] { RunSequences(true); }},
             {"tagger", [] { RunSequences(false); }}}) {
        std::cout << part.first << ":\n";
        try {
            part.second();
        } catch (const std::exception& e) {
            Check(false, std::string(part.first) + ": exception: " + e.what());
        }
    }
    fs::remove_all(work);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
