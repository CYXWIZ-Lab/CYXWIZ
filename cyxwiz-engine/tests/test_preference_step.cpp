// The preference-tuning step (DPO): the pair step the training executor runs,
// on a tiny Embedding -> TimeDistributed language model. With the policy equal
// to the reference the loss is log 2 and every margin 0; training on one batch
// raises the margin and lowers the loss; the summed gradient of both halves
// agrees with a finite difference of the loss; and the run's refusals. Also
// the epoch's margin and reward accuracy summed over batches, the reference
// Run Test builds, and the metrics a resume checkpoint keeps.
#include "preference_model_test_util.h"

#include "core/preference_step.h"
#include "core/sequence_batcher.h"
#include "core/model_builder.h"
#include "core/optimizer_step.h"
#include "core/training_checkpoint.h"

#include <cyxwiz/optimizers/sgd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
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

constexpr size_t kVocabulary = cyxwiz::test::kPreferenceVocabulary;
constexpr size_t kTokens = cyxwiz::test::kPreferenceTokens;
constexpr float kBeta = 0.5f;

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
        const TrainingConfiguration cfg = cyxwiz::test::PreferenceModelConfig();
        for (bool rejected : {false, true}) {
            SequenceSample sample;
            sample.word_ids = {1, 2, 3, 4};
            sample.rejected_word_ids = {1, 2, 4};
            (rejected ? sample.rejected_target_mask : sample.target_mask) = {1};
            SequenceBatcherConfig options;
            options.create_causal_lm_targets = true;
            bool refused = false;
            try {
                (void)SequenceBatcher({sample}, options);
            } catch (const std::invalid_argument& e) {
                refused = std::string(e.what()).find("target mask") != std::string::npos;
            }
            Require(refused, "refuse a shortened response mask before batching either side");
        }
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
        {
            for (const float beta : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                                     std::numeric_limits<float>::quiet_NaN()}) {
                bool refused = false;
                try {
                    RunPreferenceBatch(*policy, *reference, batch, beta, -100, false);
                } catch (const std::invalid_argument&) {
                    refused = true;
                }
                Require(refused, "reject a nonpositive or nonfinite DPO beta");
            }
            SequenceSample a, b;
            a.word_ids = {1, 2, 3, 4};
            a.rejected_word_ids = {1, 2, 4};
            b.word_ids = {4, 1, 2};
            b.rejected_word_ids = {4, 1, 3};
            a.row = b.row = 7;  // source row IDs do not identify token windows
            SequenceBatcherConfig options;
            options.batch_size = 1;
            options.max_sequence_length = kTokens;
            options.create_causal_lm_targets = true;
            SequenceBatcher windows({a, b}, options);
            PreferenceScoreCache scores(cfg, &windows, reference.get(), 2);
            for (int epoch = 0; epoch < 2; ++epoch) {
                windows.Reset();
                for (int i = 0; i < 2; ++i) {
                    const auto window = windows.GetNextBatch();
                    const auto plain = RunPreferenceBatch(*policy, *reference, window, kBeta, -100, true);
                    const auto cached = RunPreferenceBatch(*policy, *reference, window, kBeta, -100, true,
                                                           [] {}, &scores);
                    Require(HostValues(plain.margins) == HostValues(cached.margins) &&
                                HostValues(plain.chosen_logits) == HostValues(cached.chosen_logits) &&
                                HostValues(plain.loss) == HostValues(cached.loss),
                            "cached and uncached scores and token metrics agree");
                    for (const auto& [key, grad] : plain.gradients)
                        Require(HostValues(grad) == HostValues(cached.gradients.at(key)), "cached gradient " + key);
                }
            }
            const auto plain_margins = RunPreferenceBatch(*policy, *reference, batch, kBeta, -100, false).margins;
            PreferenceMarginAccumulator accumulated;
            accumulated.Add(plain_margins);
            accumulated.Add(plain_margins);
            PreferenceMarginSummary latest;
            const auto totals = accumulated.Read("PreferenceTest", &latest);
            const auto direct = SummarizePreferenceMargins(plain_margins);
            Require(totals.pairs == 4 && latest.mean_margin == direct.mean_margin &&
                        latest.reward_accuracy == direct.reward_accuracy,
                    "combined read reports the latest batch separately from epoch totals");
            Require(scores.Hits() == 2, "only the second pass reuses the two immutable windows");
            options.shuffle = true;
            SequenceBatcher shuffled({a, b}, options);
            PreferenceScoreCache varying(cfg, &shuffled, reference.get(), 2);
            const auto pair = shuffled.GetNextBatch();
            Require(!varying.ForBatch(*reference, pair, -100), "shuffled readers bypass the batch cache");
        }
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
        // At z = 20, subtracting sigmoid(z) from one rounds to zero in FP32.
        // There is still a small, representable gradient on the weaker pair.
        const auto gains = HostValues(RunPreferenceBatch(*policy, *reference, batch, kBeta, -100, false).margins);
        const auto least_gain = *std::min_element(gains.begin(), gains.end());
        Require(least_gain > 0.0f, "both pairs gained against the reference");
        if (least_gain > 0.0f) {
            const auto saturated = RunPreferenceBatch(*policy, *reference, batch, 20.0f / least_gain, -100, true);
            bool nonzero = false;
            for (const auto& entry : saturated.gradients) {
                const auto values = HostValues(entry.second);
                for (const float value : values) {
                    if (!std::isfinite(value)) throw std::runtime_error("nonfinite saturated gradient");
                    nonzero = nonzero || value != 0.0f;
                }
            }
            Require(nonzero, "a positive margin must retain its small FP32 gradient");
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
                const bool gradient_matches = std::fabs(numeric - g[index]) <= 2e-3f * (1.0f + std::fabs(g[index])) + 1e-4f;
                Require(gradient_matches, name + "[" + std::to_string(index) + "]: gradient " + std::to_string(g[index]) +
                                  " vs finite difference " + std::to_string(numeric));
                Require(std::fabs(g[index]) > 1e-4f, name + " has a gradient that is not 0");
            }
        }

        // (4) An epoch's margins summed over its batches: the mean margin and
        // reward accuracy of every pair seen, as the host would count them;
        // a resumed epoch continues from the saved totals.
        {
            const std::vector<std::vector<float>> batches = {{0.5f, -1.0f, 2.0f}, {0.0f, 3.0f}, {-0.25f}};
            PreferenceMarginAccumulator epoch;
            double sum = 0.0;
            uint64_t above = 0, pairs = 0;
            for (const auto& values : batches) {
                epoch.Add(Tensor({values.size()}, values.data(), DataType::Float32));
                for (float v : values) {
                    sum += v;
                    above += v > 0.0f ? 1 : 0;
                    ++pairs;
                }
            }
            const PreferenceMarginTotals read = epoch.Read("test::ReadMargins");
            Require(read.pairs == pairs, "the epoch counts every pair (" + std::to_string(read.pairs) + ")");
            Require(read.preferred == above, "pairs with a margin above 0 (0 is not) are counted: " +
                                                 std::to_string(read.preferred));
            Require(std::fabs(read.MeanMargin() - sum / static_cast<double>(pairs)) < 1e-6,
                    "the mean margin is over the epoch's pairs (" + std::to_string(read.MeanMargin()) + ")");
            Require(std::fabs(read.RewardAccuracy() - 3.0 / 6.0) < 1e-9, "reward accuracy 3 of 6");
            Require(PreferenceMarginAccumulator{}.Read("test::Empty").pairs == 0, "an empty pass reads no pairs");

            PreferenceMarginAccumulator resumed;
            PreferenceMarginTotals saved;
            saved.margin_sum = 1.5;
            saved.preferred = 1;
            saved.pairs = 3;
            resumed.Restore(saved);
            const std::vector<float> rest = {0.0f, 3.0f, -0.25f};
            resumed.Add(Tensor({rest.size()}, rest.data(), DataType::Float32));
            const PreferenceMarginTotals continued = resumed.Read("test::ReadResumed");
            Require(continued.pairs == 6 && continued.preferred == 2 &&
                        std::fabs(continued.margin_sum - 4.25) < 1e-6,
                    "a resumed epoch adds to its saved totals");

            // The pair step's margins feed it as the training loop does
            PreferenceMarginAccumulator steps;
            PreferenceStepResult result = RunPreferenceBatch(*policy, *reference, batch, kBeta, -100, false);
            steps.Add(result.margins);
            const PreferenceMarginSummary host = SummarizePreferenceMargins(result.margins);
            const PreferenceMarginTotals device = steps.Read("test::ReadStepMargins");
            Require(std::fabs(device.MeanMargin() - host.mean_margin) < 1e-5 &&
                        std::fabs(device.RewardAccuracy() - host.reward_accuracy) < 1e-6,
                    "the summed margins agree with the batch's own summary");
        }

        // (5) The refusals.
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

            // Run Test has no start weights of its own: a copy of the tested
            // model would make every margin 0, so it needs a checkpoint.
            std::string test_error;
            auto test_none = BuildPreferenceTestReference(cfg, *policy, "", test_error);
            Require(!test_none && test_error.find("needs a reference model") != std::string::npos,
                    "Run Test without a Reference checkpoint or Initialize from checkpoint is refused: " + test_error);
        }

        // A reference loaded from a checkpoint folder: the saved policy.
        {
            const fs::path folder = fs::temp_directory_path() / "cyxwiz_preference_reference_test";
            fs::remove_all(folder);
            TrainingCheckpointState state;
            state.identity.run_id = "preference-reference";
            // The metrics history a reopened run shows
            state.runtime.completed_epoch = 2;
            state.runtime.plan.validation_freq = 1;
            state.identity.loss_type = "CrossEntropy";
            state.runtime.plan.loss = "CrossEntropy";  // legacy preference checkpoint
            state.runtime.loss_history = {0.69f, 0.6f};
            state.runtime.val_loss_history = {0.68f, 0.62f};
            state.runtime.margin_history = {0.25f, -0.5f};
            state.runtime.reward_accuracy_history = {0.5f, 0.75f};
            state.runtime.val_margin_history = {0.125f, 1.5f};
            state.runtime.val_reward_accuracy_history = {0.25f, 1.0f};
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
            std::string open_error;
            const auto opened = OpenCheckpoint(folder, open_error);
            Require(opened.has_value(), "the checkpoint opens: " + open_error);
            if (opened) {
                const TrainingResumeRuntime& runtime = opened->Runtime();
                Require(runtime.plan.loss == "PreferencePairLoss" &&
                            opened->Identity().loss_type == runtime.plan.loss,
                        "recognize legacy preference history");
                Require(runtime.margin_history == state.runtime.margin_history &&
                            runtime.reward_accuracy_history == state.runtime.reward_accuracy_history &&
                            runtime.val_margin_history == state.runtime.val_margin_history &&
                            runtime.val_reward_accuracy_history == state.runtime.val_reward_accuracy_history,
                        "the margin and reward accuracy histories come back from runtime.json");
            }

            // Run Test's reference: the Data Loader's Initialize from checkpoint
            TrainingConfiguration started = cfg;
            started.initialize_from_checkpoint = folder.string();
            std::string start_error;
            auto start_reference_model = BuildPreferenceTestReference(started, *policy, "", start_error);
            Require(start_reference_model != nullptr,
                    "Run Test's reference loads from Initialize from checkpoint: " + start_error);
            PreferenceReferenceIdentity recorded;
            std::string check_error;
            auto pinned = BuildRunPreferenceReference(from_folder, *policy, true, "", nullptr, recorded, check_error);
            Require(pinned && recorded.digest.size() == 64, "pin the model payload loaded for DPO");
            auto shared_start = from_folder;
            shared_start.initialize_from_checkpoint = folder.string();
            PreferenceReferenceIdentity copied;
            auto frozen = BuildRunPreferenceReference(shared_start, *policy, true, "", nullptr, copied,
                                                      check_error, recorded.digest);
            Require(frozen && copied.digest == recorded.digest && fs::equivalent(copied.folder, folder),
                    "the same warm-start reference preserves its verified identity");
            const auto copied_result = RunPreferenceBatch(*policy, *frozen, batch, kBeta, -100, false);
            Require(std::fabs(SummarizePreferenceMargins(copied_result.margins).mean_margin) < 1e-6,
                    "the frozen warm-start policy starts with zero margin");
            auto trained = cfg;
            recorded.AttachForTesting(trained);
            Require(BuildPreferenceTestReference(cfg, *policy, "", check_error, &trained) != nullptr,
                    "Run Test uses the recorded checkpoint when the graph omits it");
            auto saved = state;
            saved.runtime.plan.loss = "PreferencePairLoss";
            recorded.Record(saved.runtime.plan);
            const auto pin_path = folder.parent_path() / "cyxwiz_preference_pinned_test";
            fs::remove_all(pin_path);
            Require(SaveTrainingCheckpoint(pin_path, CheckpointKind::Resume, *policy, *optimizer, saved, check_error),
                    "record the frozen reference with the run");
            const auto run = OpenCheckpoint(pin_path, check_error);
            Require(run.has_value(), "open pinned run");
            PreferenceReferenceIdentity restored;
            Require(run && BuildRunPreferenceReference(cfg, *policy, false, "", &*run, restored, check_error) &&
                        restored.digest == recorded.digest, "resume resolves the recorded original reference");
            fs::remove_all(folder);
            Require(SaveTrainingCheckpoint(folder, CheckpointKind::Best, *reference, *optimizer, state, check_error),
                    "replace the original with a different valid model of the same shape");
            Require(!BuildPreferenceTestReference(from_folder, *policy, "", check_error, &trained) &&
                        check_error.find("weights changed") != std::string::npos, "Run Test refuses replaced weights");
            Require(run && !BuildRunPreferenceReference(cfg, *policy, false, "", &*run, restored, check_error) &&
                        check_error.find("weights changed") != std::string::npos, "resume refuses replaced weights");
            fs::remove_all(pin_path);
            fs::remove_all(folder);

            // A checkpoint taken inside an epoch keeps the epoch's margins so far
            const fs::path inside = fs::temp_directory_path() / "cyxwiz_preference_in_epoch_test";
            fs::remove_all(inside);
            TrainingCheckpointState in_epoch_state = state;
            in_epoch_state.runtime.margin_history.clear();
            TrainingEpochProgress progress;
            progress.epoch = 3;
            progress.next_batch = 1;
            progress.margins.margin_sum = 2.5;
            progress.margins.preferred = 3;
            progress.margins.pairs = 4;
            in_epoch_state.runtime.in_epoch = progress;
            std::string inside_error;
            Require(SaveTrainingCheckpoint(inside, CheckpointKind::Resume, *policy, *optimizer, in_epoch_state,
                                           inside_error),
                    "save a checkpoint inside an epoch: " + inside_error);
            const auto reopened = OpenCheckpoint(inside, inside_error);
            Require(reopened && reopened->Runtime().plan.loss == "PreferencePairLoss",
                    "recognize legacy preference pairs before the first completed epoch");
            Require(reopened && reopened->Runtime().in_epoch &&
                        reopened->Runtime().in_epoch->margins.pairs == 4 &&
                        reopened->Runtime().in_epoch->margins.preferred == 3 &&
                        reopened->Runtime().in_epoch->margins.margin_sum == 2.5,
                    "the epoch's margins so far come back: " + inside_error);
            fs::remove_all(inside);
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
