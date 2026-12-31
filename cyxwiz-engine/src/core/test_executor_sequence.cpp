#include "test_executor.h"
#include "label_policy.h"
#include "model_builder.h"
#include "preference_step.h"
#include "training_pass.h"
#include <cyxwiz/utilities.h>
#include <spdlog/spdlog.h>

#include <cmath>

namespace cyxwiz {

void TestExecutor::TestCausalSequence(TestRoleBatcher role, int batch_size, TestBatchCallback batch_cb,
                                      TestCompleteCallback complete_cb) {
    // Public Test owns exception cleanup and the testing flag. The windows are
    // the run's test part, or a supplied Test dataset read whole (e.g. frozen
    // token windows); either way their vocabulary must equal the model's
    // frozen vocabulary (checked below), so a corpus encoded with a different
    // tokenizer fails closed.
    if (batch_size <= 0 || !model_ || !role.sequences || !config_.sequence_batch.create_causal_lm_targets) {
        throw std::runtime_error(
            "Sequence Run Test requires an active causal-LM model and a sequence "
            "dataset (the configured test split, or a supplied Test dataset "
            "encoded with the model's vocabulary).");
    }
    if (config_.sequence_batch.expected_token_vocabulary.empty()) {
        throw std::runtime_error(
            "Sequence Run Test has no frozen vocabulary contract. Train or "
            "load the model with its validated sequence preparation first.");
    }
    if (role.id_to_label != config_.sequence_batch.expected_token_vocabulary ||
        role.token_vocabulary != config_.output_size) {
        throw std::runtime_error("Sequence Run Test vocabulary differs from the active model.");
    }
    if (!labels_) throw std::runtime_error("Sequence Run Test has no label policy for its windows.");
    IBatcher& windows = *role.sequences;
    if (windows.GetNumBatches() == 0) throw std::runtime_error("Sequence Run Test has no test windows.");
    if (!Initialize(batch_size)) throw std::runtime_error("Sequence test initialization failed.");
    if (loss_->GetReduction() == Reduction::None)
        throw std::runtime_error("Sequence Run Test requires a scalar loss reduction.");
    model_->SetTraining(false);
    // Preference Loss (DPO): the pair loss against the run's reference model,
    // as the run's validation scores it (a plain cross-entropy on the chosen
    // window would not be the graph's loss).
    std::unique_ptr<IExecutableModel> reference;
    float beta = 0.1f;
    if (config_.loss_type == gui::NodeType::PreferencePairLoss) {
        const std::string& tokenizer = config_.sequence_batch.tokenizer_vocabulary_artifact;
        const std::string tokenizer_sha256 =
            tokenizer.empty() ? std::string{} : Utilities::HashText(tokenizer, "sha256").sha256_hash;
        std::string error;
        reference = BuildPreferenceTestReference(config_, *model_, tokenizer_sha256, error,
                                                 trained_ ? &trained_->config : nullptr);
        if (!reference) throw std::runtime_error(error);
        beta = ResolveLossConfiguration(config_, labels_.get()).beta.value_or(0.1f);
    }
    PreferenceMarginAccumulator pair_margins;
    PreferenceMarginTotals margin_totals;
    UpdateMetrics([&](TestingMetrics& m) {
        m = TestingMetrics{};
        m.causal_lm_mode = true;
        m.preference_mode = reference != nullptr;
        m.is_testing = true;
        m.total_batches = static_cast<int>(windows.GetNumBatches());
    });
    // The run's evaluation (training_pass.h, TOFIX242 2.3e): the loss weighted
    // by each batch's counted tokens and the next-token counts summed on the
    // device, read on the report cadence and at the end.
    ObjectivePass pass(*objective_, role.id_to_label, true);
    PassMetrics& metrics = pass.First();
    if (labels_->mode != LabelMode::CausalLM)
        throw std::runtime_error("Sequence test batch is missing generated integer targets.");
    TrainingPassBatches batches(windows, *labels_);
    TrainingStepInput step;
    const auto start = std::chrono::steady_clock::now();
    const int total = static_cast<int>(windows.GetNumBatches());
    int64_t windows_seen = 0;
    int batches_seen = 0;
    bool read_last = false;
    float accuracy = 0.0f;
    const auto read_sums = [&]() {
        pass.Read("TestExecutor::ReadSequenceLoss", "TestExecutor::ReadSequenceAccuracy");
        accuracy = metrics.Accuracy();
        const float loss = pass.Total();  // times the node's Weight, as in training
        const uint64_t valid = metrics.Total(), correct = metrics.Correct();
        if (reference) margin_totals = pair_margins.Read("TestExecutor::ReadPreferenceMargins");
        UpdateMetrics([&](TestingMetrics& m) {
            if (reference) {
                m.test_margin = static_cast<float>(margin_totals.MeanMargin());
                m.test_reward_accuracy = static_cast<float>(margin_totals.RewardAccuracy());
                m.preference_pairs = static_cast<size_t>(margin_totals.pairs);
            }
            m.total_target_values = static_cast<size_t>(valid);
            m.correct_predictions = static_cast<int64_t>(correct);
            m.test_accuracy = accuracy;
            m.test_loss = loss;
        });
    };
    while (!batches.Complete() && !ShouldStop()) {
        if (!batches.Next(step)) break;
        if (reference) {
            PreferenceStepResult pairs = RunPreferenceBatch(*model_, *reference, *step.batch, beta,
                                                            static_cast<int>(step.ignore_index), false);
            metrics.AddLoss(pairs.loss, LossAggregationWeightValue{static_cast<float>(pairs.pairs), nullptr});
            metrics.Add(step, pairs.chosen_logits, true);
            pair_margins.Add(pairs.margins);
        } else {
            EvaluateStep(*model_, config_, batches, step, pass);
        }
        windows_seen += static_cast<int64_t>(step.size);
        ++batches_seen;
        read_last = batches_seen <= 1 || step.last || batches_seen >= total ||
                    (config_.log_interval > 0 && batches_seen % config_.log_interval == 0);
        if (read_last) read_sums();
        UpdateMetrics([&](TestingMetrics& m) {
            m.current_batch = batches_seen;
            m.total_samples = windows_seen;
            m.status_message = "Testing next-token predictions";
        });
        if (batch_cb) batch_cb(batches_seen, total, accuracy);
    }
    if (batches_seen > 0 && !read_last) read_sums();
    // Shown, with a warning, as the row path does (owner 2026-12-03)
    if (batches_seen > 0 && !metrics.totals.finite)
        spdlog::warn("TestExecutor: the sequence test loss is {} (a diverged model, or NaN / infinite values "
                     "in its weights)",
                     std::isnan(metrics.totals.loss_sum) ? "NaN" : "infinite");
    if (!ShouldStop() && metrics.Total() == 0)
        throw std::runtime_error("Sequence Run Test has no valid target tokens.");
    const float seconds = std::chrono::duration<float>(std::chrono::steady_clock::now()-start).count();
    UpdateMetrics([&](TestingMetrics& m) {
        m.is_testing = false;
        m.is_complete = !ShouldStop();
        m.status_message = ShouldStop()  ? "Testing cancelled"
                           : reference ? "Preference testing complete"
                                       : "Causal LM testing complete";
        m.total_time_seconds = seconds;
        m.samples_per_second = seconds > 0 ? windows_seen / seconds : 0;
    });
    is_testing_.store(false);
    const auto result = GetMetrics();
    spdlog::info("TestExecutor: causal_lm status='{}' windows={} tokens={} loss={:.6f} token_accuracy={:.6f}{}",
        result.status_message, windows_seen, result.total_target_values, result.test_loss, result.test_accuracy,
        result.preference_mode ? fmt::format(" pairs={} margin={:.6f} reward_accuracy={:.6f}", result.preference_pairs,
                                             result.test_margin, result.test_reward_accuracy)
                               : std::string());
    if (complete_cb) complete_cb(result);
}

} // namespace cyxwiz
