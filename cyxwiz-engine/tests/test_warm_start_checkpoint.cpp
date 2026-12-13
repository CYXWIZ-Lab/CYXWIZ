// Warm start from a checkpoint (TOFIX143 P2): weights only, tokenizer identity,
// exact parameter compatibility, and provenance written by later checkpoints.
// One reader (TOFIX242 2.6c): a checkpoint of format 1.0 or a checkpoint v2
// (a resume checkpoint too), or a run folder's best; a format 1.0 checkpoint
// saved before BatchNorm kept its running statistics is refused, not filled.
#include "format_one_checkpoint_fixture.h"
#include "core/executable_model.h"
#include "core/model_builder.h"
#include "core/training_checkpoint.h"
#include <cyxwiz/optimizers/adam.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void Require(bool ok, const std::string& why) { ++checks; if (!ok) throw std::runtime_error(why); }

TrainingConfiguration Config(int hidden) {
    TrainingConfiguration cfg;
    cfg.input_size = 4; cfg.output_size = 2;
    cfg.preprocessing_domain = PreprocessingDomain::Tabular;
    CompiledLayer a; a.type = gui::NodeType::Dense; a.node_id = 1; a.name = "Hidden"; a.units = hidden;
    a.input_shape = {4}; a.output_shape = {static_cast<size_t>(hidden)};
    CompiledLayer b; b.type = gui::NodeType::Dense; b.node_id = 2; b.name = "Output"; b.units = 2;
    b.input_shape = {static_cast<size_t>(hidden)}; b.output_shape = {2};
    cfg.layers = {a, b};
    cfg.loss_type = gui::NodeType::CrossEntropyLoss; cfg.optimizer_type = gui::NodeType::Adam;
    return cfg;
}

std::shared_ptr<SequentialModel> Model(int hidden) {
    auto built = BuildSequentialFromConfig(Config(hidden));
    Require(built.ok(), "model build");
    return std::shared_ptr<SequentialModel>(std::move(built.model));
}

// Warm start into a layer stack (through the executable model it trains as).
std::optional<CheckpointMetadata> WarmStart(const fs::path& checkpoint, const std::shared_ptr<SequentialModel>& model,
                                            const std::string& tokenizer_sha256, std::string& error,
                                            const TrainingConfiguration& run = {}) {
    SequentialExecutableModel executable(model);
    return LoadWarmStartCheckpoint(checkpoint, static_cast<IExecutableModel&>(executable), tokenizer_sha256, run, error);
}

std::map<std::string, std::vector<float>> Weights(SequentialModel& model) {
    std::map<std::string, std::vector<float>> result;
    for (const auto& [name, tensor] : model.GetParameters()) {
        const auto* data = tensor.ReadData<float>();
        result[name] = std::vector<float>(data, data + tensor.NumElements());
    }
    return result;
}

nlohmann::json ReadJson(const fs::path& path) { std::ifstream file(path); return nlohmann::json::parse(file); }
void WriteJson(const fs::path& path, const nlohmann::json& value) { std::ofstream file(path); file << value.dump(2); }
}

int main() {
    try {
        const fs::path run = fs::temp_directory_path() / "cyxwiz_warm_start_test" / "train-1";
        fs::remove_all(run.parent_path());
        auto source = Model(3);
        // A format 1.0 best, as an older Engine wrote it, naming its tokenizer.
        const fs::path best = run / "best";
        Require(test::WriteFormatOneCheckpoint(best, source->GetParameters(),
                                               {{"tokenizer_sha256", "abc123"}, {"context", 256}}),
                "save");
        auto metadata = ReadJson(best / "metadata.json");
        std::string error;
        // A format 1.0 checkpoint whose Engine recorded the run's compute path keeps it.
        {
            auto with_path = metadata;
            with_path["compute_path"] = {{"policy", "default"}, {"parts", nlohmann::json::array()}};
            WriteJson(best / "metadata.json", with_path);
            const auto opened = OpenCheckpoint(best, error);
            Require(opened && nlohmann::json::parse(opened->Record().compute_path_json, nullptr, false) ==
                                  with_path["compute_path"],
                    "a format 1.0 checkpoint's compute path record is read: " + error);
            WriteJson(best / "metadata.json", metadata);
        }

        // Weights arrive exactly; the source checkpoint's learning rate is not applied.
        auto target = Model(3);
        Require(Weights(*target) != Weights(*source), "fresh model differs before warm start");
        auto loaded = WarmStart(best, target, "abc123", error);
        Require(loaded.has_value(), "warm start: " + error);
        Require(Weights(*target) == Weights(*source), "weights copied exactly");
        auto trailing = Model(3);
        Require(WarmStart(best.string() + "/", trailing, "abc123", error).has_value(), "trailing slash: " + error);

        // A tokenizer mismatch fails before the model is touched.
        auto untouched = Model(3);
        const auto before = Weights(*untouched);
        Require(!WarmStart(best, untouched, "xyz789", error), "tokenizer mismatch must fail");
        Require(error.find("tokenizer differs") != std::string::npos, "mismatch message: " + error);
        Require(Weights(*untouched) == before, "failed warm start leaves the model unchanged");

        // Shape and existence errors name the problem.
        auto wider = Model(5);
        Require(!WarmStart(best, wider, "abc123", error), "shape mismatch must fail");
        Require(error.find("shape mismatch") != std::string::npos || error.find("count") != std::string::npos,
                "shape message: " + error);
        Require(!WarmStart(run / "missing", target, "abc123", error), "missing folder must fail");

        // Checkpoints from before TOFIX143: identity from the same run's previews.
        metadata.erase("tokenizer_sha256");
        WriteJson(best / "metadata.json", metadata);
        Require(!WarmStart(best, Model(3), "abc123", error), "no identity must fail");
        Require(error.find("no tokenizer identity") != std::string::npos, "no-identity message: " + error);
        fs::create_directories(run / "generation_previews");
        WriteJson(run / "generation_previews" / "epoch_1.json", {{"tokenizer_sha256", "abc123"}});
        Require(WarmStart(best, Model(3), "abc123", error).has_value(), "preview identity: " + error);
        Require(!WarmStart(best, Model(3), "xyz789", error), "preview identity mismatch must fail");
        WriteJson(run / "generation_previews" / "epoch_2.json", {{"tokenizer_sha256", "other"}});
        Require(!WarmStart(best, Model(3), "abc123", error), "disagreeing previews must fail");
        // Runs without a tokenizer (non-language models) need no identity.
        Require(WarmStart(best, Model(3), "", error).has_value(), "no tokenizer expected: " + error);

        // A run folder means its best.
        Require(WarmStart(run, Model(3), "", error).has_value(), "a run folder warm-starts from its best: " + error);

        // A checkpoint v2 (here a resume checkpoint): the same weights; its
        // tokenizer is its identity.
        {
            CheckpointTokenizer tokenizer;
            tokenizer.config_json = "{\"type\": \"word\"}";
            tokenizer.vocabulary = "[PAD]\n[UNK]\nthe\n";
            tokenizer.sequence_length = 8;
            TrainingCheckpointState state;
            state.identity.run_id = "train-v2";
            state.runtime.plan.epochs = 1;
            state.tokenizer = tokenizer;
            SequentialExecutableModel executable(source);
            AdamOptimizer optimizer(0.01);
            const fs::path v2 = run.parent_path() / "train-v2" / TrainingResumeCheckpointName(2, 0);
            Require(SaveTrainingCheckpoint(v2, CheckpointKind::Resume, executable, optimizer, state, error),
                    "save a checkpoint v2: " + error);
            auto from_v2 = Model(3);
            const auto v2_loaded = WarmStart(v2, from_v2, tokenizer.Sha256(), error);
            Require(v2_loaded.has_value(), "a checkpoint v2 warm-starts: " + error);
            Require(Weights(*from_v2) == Weights(*source), "its weights copied exactly");
            Require(!WarmStart(v2, Model(3), "xyz789", error) && error.find("tokenizer differs") != std::string::npos,
                    "a checkpoint v2's tokenizer is its identity: " + error);
        }

        // The new run records where it started (runtime.json).
        {
            TrainingCheckpointState state;
            state.identity.run_id = "train-2";
            state.runtime.initialized_from = best.string();
            // The run's compute path record so far, as the executor sets it before each save
            state.runtime.compute_path_json =
                R"({"policy":"strict_path","requested_device":"cuda:0","parts":[{"family":"recurrent","expected":"cyxwiz.nvidia-cublas-cell","ran":"cyxwiz.nvidia-cublas-cell"}]})";
            SequentialExecutableModel executable(target);
            AdamOptimizer optimizer(0.01);
            const fs::path warm = run.parent_path() / "train-2" / TrainingBestCheckpointName(1);
            Require(SaveTrainingCheckpoint(warm, CheckpointKind::Best, executable, optimizer, state, error),
                    "save warm-started: " + error);
            const auto reloaded = OpenCheckpoint(warm, error);
            Require(reloaded && reloaded->Record().initialized_from == best.string(), "provenance round trip: " + error);
            const auto written = ReadJson(warm / "runtime.json");
            Require(written.contains("compute_path") && written["compute_path"]["policy"] == "strict_path" &&
                        written["compute_path"]["parts"][0]["family"] == "recurrent",
                    "the compute path record is written into the checkpoint's runtime");
            const auto record = nlohmann::json::parse(reloaded->Record().compute_path_json, nullptr, false);
            Require(record.is_object() && record == written["compute_path"], "and comes back with the checkpoint");
        }
        // BatchNorm's running statistics are state, not trained: named as
        // such, saved with the weights; a checkpoint from before they were
        // saved is refused (no loader fills them in).
        {
            const auto bn_model = [] {
                auto model = std::make_unique<SequentialModel>();
                model->Add<LinearModule>(4, 3);
                model->Add<BatchNormModule>(3);
                return model;
            };
            auto bn = bn_model();
            const std::set<std::string> state{"layer1.running_mean", "layer1.running_var"};
            Require(bn->GetStateParameterNames() == state, "the BatchNorm running statistics are its state");
            Require(bn->GetParameters().count("layer1.running_mean") == 1, "state is saved with the weights");
            Require(bn->GetGradients().count("layer1.running_mean") == 0, "state has no gradient");
            const fs::path bn_run = run.parent_path() / "train-bn";
            Require(test::WriteFormatOneCheckpoint(bn_run / "best", bn->GetParameters()), "save BatchNorm model");
            const fs::path manifest_path = bn_run / "best" / "model" / "manifest.json";
            auto manifest = ReadJson(manifest_path);
            manifest.erase("layer1_running_mean.bin");
            manifest.erase("layer1_running_var.bin");
            WriteJson(manifest_path, manifest);
            const std::shared_ptr<SequentialModel> bn_target = bn_model();
            const auto bn_before = Weights(*bn_target);
            Require(!WarmStart(bn_run / "best", bn_target, "", error) &&
                        error.find("running statistics") != std::string::npos,
                    "a checkpoint saved before BatchNorm kept its running statistics is refused, naming why: " + error);
            Require(Weights(*bn_target) == bn_before, "the refused checkpoint leaves the model unchanged");
        }
        // A frozen layer stays part of the model: saved and loaded with the
        // rest, never stepped (weight decay included), and without a gradient.
        {
            auto frozen = Model(3);
            const size_t all = frozen->GetParameters().size();
            frozen->FreezeLayer(0);
            const auto frozen_names = frozen->GetFrozenParameterNames();
            Require(!frozen_names.empty(), "the frozen layer's parameters are named");
            for (const auto& name : frozen_names) Require(name.rfind("layer0.", 0) == 0, "frozen name " + name);
            Require(frozen->GetParameters().size() == all, "a frozen layer stays in the model's parameters");
            Require(frozen->GetTrainableParameters().size() == all - frozen_names.size(),
                    "the optimizer is handed the other layers only");

            const std::vector<float> rows{0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f, 0.0f, 3.0f};
            const std::vector<float> ones(4, 1.0f);
            AdamWOptimizer optimizer(0.05, 0.9, 0.999, 1e-8, 0.1);
            const auto frozen_before = Weights(*frozen);
            for (int step = 0; step < 3; ++step) {
                frozen->Forward(Tensor({2, 4}, rows.data()));
                frozen->Backward(Tensor({2, 2}, ones.data()));
                for (const auto& [name, gradient] : frozen->GetGradients())
                    Require(!frozen_names.count(name), "no gradient is reported for " + name);
                frozen->UpdateParameters(&optimizer);
            }
            const auto after = Weights(*frozen);
            bool others_moved = false;
            for (const auto& [name, values] : after) {
                if (frozen_names.count(name)) Require(values == frozen_before.at(name), name + " is unchanged, bit for bit");
                else others_moved = others_moved || values != frozen_before.at(name);
            }
            Require(others_moved, "the layers that are not frozen still train");

            const fs::path frozen_best = run.parent_path() / "train-frozen" / TrainingBestCheckpointName(3);
            {
                SequentialExecutableModel executable(frozen);
                AdamWOptimizer frozen_optimizer(0.05, 0.9, 0.999, 1e-8, 0.1);
                Require(SaveTrainingCheckpoint(frozen_best, CheckpointKind::Best, executable, frozen_optimizer,
                                               TrainingCheckpointState{RunIdentity{"train-frozen"}}, error),
                        "save frozen model: " + error);
            }
            auto reloaded = Model(3);
            SequentialExecutableModel reloaded_executable(reloaded);
            const auto frozen_view = OpenCheckpoint(frozen_best, error);
            Require(frozen_view && frozen_view->LoadModel(reloaded_executable, error),
                    "the checkpoint loads into a model with nothing frozen: " + error);
            Require(Weights(*reloaded) == after, "the checkpoint holds the frozen layer's weights too");
        }
        fs::remove_all(run.parent_path());
        std::cout << "Warm start checkpoint passed: " << checks << " checks\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
