// The preference-tuning step (DPO): the pair step the training executor runs,
// on a tiny Embedding -> TimeDistributed language model. With the policy equal
// to the reference the loss is log 2 and every margin 0; training on one batch
// raises the margin and lowers the loss; the summed gradient of both halves
// agrees with a finite difference of the loss; and the run's refusals.
#include "core/preference_step.h"
#include "core/model_builder.h"
#include "core/optimizer_step.h"
#include "core/training_checkpoint.h"

#include <cyxwiz/optimizers/sgd.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {

int failures = 0;
int checks = 0;

void Require(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

constexpr size_t kVocabulary = 6;
constexpr size_t kTokens = 4;
constexpr float kBeta = 0.5f;

TrainingConfiguration LanguageModelConfig() {
    TrainingConfiguration cfg;
    cfg.sequence_batch.enabled = true;
    cfg.sequence_batch.create_causal_lm_targets = true;
    cfg.input_size = kTokens;
    cfg.output_size = kVocabulary;
    cfg.loss_type = gui::NodeType::PreferencePairLoss;
    cfg.optimizer_type = gui::NodeType::SGD;
    cfg.learning_rate = 0.02f;
    CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    embedding.parameters["num_embeddings"] = std::to_string(kVocabulary);
    embedding.parameters["embedding_dim"] = "5";
    CompiledLayer head;
    head.type = gui::NodeType::TimeDistributed;
    head.units = static_cast<int>(kVocabulary);
    head.parameters["units"] = std::to_string(kVocabulary);
    cfg.layers = {embedding, head};
    return cfg;
}

Tensor Ids(const std::vector<int64_t>& values) {
    return Tensor({values.size() / kTokens, kTokens}, values.data(), DataType::Int64);
}

// Two pairs; prompt positions and padding are -100 in the targets.
Batch PairBatch() {
    Batch batch;
    batch.size = 2;
    batch.data = Ids({1, 2, 3, 0, 4, 5, 0, 0});
    batch.labels = Ids({-100, 3, 0, -100, 5, -100, -100, -100});
    batch.paired_data = Ids({1, 2, 4, 0, 4, 1, 2, 0});
    batch.paired_labels = Ids({-100, 4, 0, -100, 1, 2, -100, -100});
    return batch;
}

std::unique_ptr<IExecutableModel> BuildPolicy(const TrainingConfiguration& cfg) {
    BuiltExecutableModel built = BuildExecutableFromConfig(cfg);
    if (!built.ok()) throw std::runtime_error("model build: " + built.error_message);
    return std::move(built.model);
}

float LossOf(IExecutableModel& policy, IExecutableModel& reference, const Batch& batch) {
    return RunPreferenceBatch(policy, reference, batch, kBeta, -100, false).loss.ReadData<float>()[0];
}

std::vector<float> HostValues(const Tensor& tensor) {
    const float* values = tensor.ReadData<float>();
    return std::vector<float>(values, values + tensor.NumElements());
}

void SetEntry(IExecutableModel& model, const std::string& name, size_t index, float value) {
    auto params = model.GetParameters();
    std::vector<float> values = HostValues(params.at(name));
    values[index] = value;
    params[name] = Tensor(params.at(name).Shape(), values.data(), DataType::Float32);
    model.SetParameters(params);
}

}  // namespace

int main() {
    try {
        const TrainingConfiguration cfg = LanguageModelConfig();
        const Batch batch = PairBatch();
        auto policy = BuildPolicy(cfg);
        std::string error;
        auto reference = BuildPreferenceReference(cfg, *policy, true, "", error);
        Require(reference != nullptr, "the reference is a copy of the start weights: " + error);
        if (!reference) throw std::runtime_error("no reference");
        const auto start_reference = DeepCopyTensors(reference->GetParameters());

        // (1) Policy == reference: every margin is 0 and the loss is log 2.
        policy->SetTraining(true);
        {
            PreferenceStepResult first = RunPreferenceBatch(*policy, *reference, batch, kBeta, -100, true);
            Require(first.pairs == 2, "two pairs");
            const float loss = first.loss.ReadData<float>()[0];
            Require(std::fabs(loss - std::log(2.0f)) < 1e-5f, "the first loss is log 2 (got " + std::to_string(loss) + ")");
            for (float m : HostValues(first.margins)) Require(std::fabs(m) < 1e-5f, "a margin of 0 at the start");
            Require(first.chosen_logits.Shape() == std::vector<size_t>({2, kTokens, kVocabulary}),
                    "the chosen window's logits for the token metrics");
            Require(!first.gradients.empty(), "the training step returns gradients");
        }

        // (2) Steps on the batch through the run's optimizer step: the margin
        // rises, the loss falls below log 2 and the reference stays as it was.
        BuiltExecutableModel built = BuildExecutableFromConfig(cfg);
        std::unique_ptr<Optimizer> optimizer = std::move(built.optimizer);
        if (!optimizer) throw std::runtime_error("no optimizer");
        OptimizerStepSettings settings;
        float previous_margin = 0.0f;
        bool rising = true;
        float last_loss = 0.0f;
        PreferenceMarginSummary summary;
        for (int step = 0; step < 30; ++step) {
            PreferenceStepResult result = RunPreferenceBatch(*policy, *reference, batch, kBeta, -100, true);
            last_loss = result.loss.ReadData<float>()[0];
            summary = SummarizePreferenceMargins(result.margins);
            if (step > 0 && summary.mean_margin < previous_margin - 1e-6f) rising = false;
            previous_margin = summary.mean_margin;
            ApplyOptimizerStep(*policy, *optimizer, result.gradients, settings);
        }
        const float trained_loss = LossOf(*policy, *reference, batch);
        Require(rising, "the mean margin rises step after step");
        Require(summary.mean_margin > 0.5f, "the mean margin grew (" + std::to_string(summary.mean_margin) + ")");
        Require(summary.reward_accuracy == 1.0f, "every pair prefers its chosen answer after training");
        Require(trained_loss < std::log(2.0f) - 0.1f, "the loss fell below log 2 (" + std::to_string(trained_loss) + ")");
        Require(trained_loss <= last_loss + 1e-6f, "the last step lowered the loss again");
        for (const auto& [name, tensor] : reference->GetParameters()) {
            const std::vector<float> now = HostValues(tensor);
            const std::vector<float> before = HostValues(start_reference.at(name));
            Require(now == before, "the reference's " + name + " is never stepped");
        }

        // (3) The summed gradient against a finite difference of the loss, on
        // the largest entry of every parameter, away from the start point.
        {
            PreferenceStepResult result = RunPreferenceBatch(*policy, *reference, batch, kBeta, -100, true);
            const auto params = policy->GetParameters();
            for (const auto& [name, gradient] : result.gradients) {
                Require(params.count(name) == 1, "the gradient " + name + " names a parameter");
                if (!params.count(name)) continue;
                const std::vector<float> g = HostValues(gradient);
                size_t index = 0;
                for (size_t i = 1; i < g.size(); ++i)
                    if (std::fabs(g[i]) > std::fabs(g[index])) index = i;
                const float value = HostValues(params.at(name))[index];
                const float eps = 1e-2f;
                SetEntry(*policy, name, index, value + eps);
                const float up = LossOf(*policy, *reference, batch);
                SetEntry(*policy, name, index, value - eps);
                const float down = LossOf(*policy, *reference, batch);
                SetEntry(*policy, name, index, value);
                const float numeric = (up - down) / (2.0f * eps);
                const bool near = std::fabs(numeric - g[index]) <= 2e-3f * (1.0f + std::fabs(g[index])) + 1e-4f;
                Require(near, name + "[" + std::to_string(index) + "]: gradient " + std::to_string(g[index]) +
                                  " vs finite difference " + std::to_string(numeric));
                Require(std::fabs(g[index]) > 1e-4f, name + " has a gradient that is not 0");
            }
        }

        // (4) The refusals.
        {
            Batch unpaired = PairBatch();
            unpaired.paired_data = Tensor();
            unpaired.paired_labels = Tensor();
            std::string message;
            try {
                RunPreferenceBatch(*policy, *reference, unpaired, kBeta, -100, true);
            } catch (const std::exception& e) {
                message = e.what();
            }
            Require(message == kPreferencePairsMissing, "a batch without pairs is refused: " + message);

            std::string none_error;
            auto none = BuildPreferenceReference(cfg, *policy, false, "", none_error);
            Require(!none && none_error.find("needs a reference model") != std::string::npos,
                    "no reference checkpoint and no start weights is refused: " + none_error);

            TrainingConfiguration missing = cfg;
            missing.loss_params["reference_checkpoint"] = "  /nonexistent/cyxwiz_preference_reference  ";
            Require(PreferenceReferenceCheckpoint(missing) == "/nonexistent/cyxwiz_preference_reference",
                    "the reference checkpoint is read trimmed");
            std::string missing_error;
            auto absent = BuildPreferenceReference(missing, *policy, true, "", missing_error);
            Require(!absent && missing_error.find("could not be loaded") != std::string::npos,
                    "a reference checkpoint that cannot be opened is refused: " + missing_error);

            Require(PreferenceRunRefusal(cfg, true).empty(), "a causal token-window run can tune preferences");
            Require(!PreferenceRunRefusal(cfg, false).empty(), "a run without token windows is refused");
            TrainingConfiguration tagging = cfg;
            tagging.sequence_batch.create_causal_lm_targets = false;
            Require(!PreferenceRunRefusal(tagging, true).empty(), "a token tagging run is refused");
        }

        // A reference loaded from a checkpoint folder: the saved policy.
        {
            const fs::path folder = fs::temp_directory_path() / "cyxwiz_preference_reference_test";
            fs::remove_all(folder);
            TrainingCheckpointState state;
            state.identity.run_id = "preference-reference";
            std::string save_error;
            Require(SaveTrainingCheckpoint(folder, CheckpointKind::Best, *policy, *optimizer, state, save_error),
                    "save the policy as a checkpoint: " + save_error);
            TrainingConfiguration from_folder = cfg;
            from_folder.loss_params["reference_checkpoint"] = folder.string();
            std::string load_error;
            auto loaded = BuildPreferenceReference(from_folder, *policy, false, "", load_error);
            Require(loaded != nullptr, "the reference loads from its checkpoint folder: " + load_error);
            if (loaded) {
                PreferenceStepResult same = RunPreferenceBatch(*policy, *loaded, batch, kBeta, -100, false);
                Require(std::fabs(same.loss.ReadData<float>()[0] - std::log(2.0f)) < 1e-5f,
                        "against a reference saved from the policy the loss is log 2 again");
            }
            fs::remove_all(folder);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
    if (failures == 0) {
        std::cout << "Preference step test passed: " << checks << " checks\n";
        return EXIT_SUCCESS;
    }
    std::cerr << failures << " failure(s) of " << checks << " checks\n";
    return EXIT_FAILURE;
}
