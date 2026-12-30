// A graph of two encoders that learns matching pairs trains, stops, resumes and
// is tested (TOFIX222), through the Engine's own path: a paired speech set
// registered as the loader registers it, the graph compiled, and the media
// recipe building the batcher and the run.
//
// The set and the graph are matching_pairs_run_test_util.h's: 64 tones whose
// texts say their pitch and length, 32 Train, 16 Validation and 16 Test rows;
// text -> Embedding -> GRU -> Dense and audio -> Mel -> GRU -> Dense into Paired
// Embeddings and Matching Pairs Loss, in both forms.
//
// Checked, for each form: the validation loss falls clearly below that of a
// model that guesses, and does not when the texts are shuffled, and so for the
// mean recall; the run claims no accuracy and no MAE in its metrics, callbacks,
// log, trace, saved epochs, checkpoints, run comparison and Run Test, and no
// recall of its Train rows; its best epoch and early stopping go by the mean
// recall of the Validation rows, and a resume goes on with them; the validation
// and Run Test losses are the rows' mean counted by hand with each batch's own
// lengths, the last smaller batch included, and their recalls those of a search
// over the whole part, sorted by hand; a run resumed inside an epoch and at its
// end has the straight run's weights and optimizer state, bit for bit on the CPU.
//
// Then the batcher's numbers of which rows are the same item: a loss that
// compares them gives every row the loss it has from the texts themselves.
//
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "matching_pairs_run_test_util.h"

#include "../src/core/debug_run_paths.h"
#include "../src/core/layer_capture_store.h"
#include "../src/core/model_builder.h"
#include "../src/core/pair_recall_collector.h"
#include "../src/core/run_measure.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_results_export.h"
#include "../src/core/test_results_presentation.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_dashboard_presentation.h"
#include "../src/core/training_pass.h"
#include "../src/core/training_run_comparison.h"

#include <cyxwiz/losses/matching_pairs.h>

#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace runs = cyxwiz::test::pair_runs;
namespace paired = cyxwiz::test::paired_graph;
using runs::Entry;
using runs::Run;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

constexpr int kBatch = 8;
constexpr int kEpochs = 30;

// The loss of a model whose scores say nothing, on batches of 8 different
// items. Softmax: every score equal, ln 8. Sigmoid: the best such model says
// "one of 8" to every pair, so its bias is -ln 7: ln 8 + 7 ln(8/7).
double GuessLoss(const std::string& form) {
    const double n = kBatch;
    return form == "softmax" ? std::log(n) : std::log(n) + (n - 1.0) * std::log(n / (n - 1.0));
}

cyxwiz::TrainingConfiguration Compiled(const std::string& form, const std::string& dataset, int epochs, int batch) {
    paired::MatchingPairs m = runs::PairsGraph(form, epochs, batch);
    m.g.Node(m.g.speech).parameters["dataset_name"] = dataset;
    cyxwiz::TrainingConfiguration config = paired::Compile(m.g);
    Check(!config.HasErrors() && config.batch_size == batch && config.epochs == epochs,
          form + " compiles on the registered set: " + paired::ErrorsOf(config));
    config.early_stopping_patience = 0;
    config.save_best_checkpoint = false;  // the last weights, not a restored best
    return config;
}

// What the log said while this lives.
class LogText {
public:
    LogText() : sink_(std::make_shared<spdlog::sinks::ostream_sink_mt>(text_)) {
        sink_->set_pattern("%v");
        spdlog::default_logger()->sinks().push_back(sink_);
    }
    ~LogText() {
        auto& sinks = spdlog::default_logger()->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
    }
    std::vector<std::string> Lines() const {
        std::vector<std::string> lines;
        std::istringstream in(text_.str());
        for (std::string line; std::getline(in, line);) lines.push_back(line);
        return lines;
    }

private:
    std::ostringstream text_;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> sink_;
};

std::string FileText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

double Least(const std::vector<float>& values) {
    return values.empty() ? std::nan("") : static_cast<double>(*std::min_element(values.begin(), values.end()));
}

// ------------------------------------------------------------- it learns --

void TestLearns(const std::string& form, const Run& run, const Run& shuffled) {
    std::cout << form << ": it learns which text is which sound\n";
    const auto& m = run.metrics;
    const double guess = GuessLoss(form);
    Check(run.Completed() && m.val_loss_history.size() == static_cast<size_t>(kEpochs), "it trains: " + run.Status());
    Check(shuffled.Completed(), "so does the set whose texts are shuffled: " + shuffled.Status());
    if (m.val_loss_history.empty() || shuffled.metrics.val_loss_history.empty()) return;
    const double learned = m.val_loss_history.back(), least_shuffled = Least(shuffled.metrics.val_loss_history);
    std::printf("    validation loss %.4f to %.4f, shuffled at best %.4f, a guess %.4f; Train %.4f to %.4f, shuffled to %.4f\n",
                m.val_loss_history.front(), learned, least_shuffled, guess, m.loss_history.front(), m.loss_history.back(),
                shuffled.metrics.loss_history.back());
    // Measured on the CPU with model and shuffling seeds 7 to 11, 30 epochs: the
    // pairs end at 0.02 to 0.17 of a guess (Softmax) and 0.35 to 0.64 (Sigmoid);
    // the lowest of the shuffled is never under 1.00. The limits stand outside
    // those, for another device's order of adding.
    Check(learned < 0.7 * guess, "the validation loss ends far below a guess (" + std::to_string(learned) + " of " +
                                     std::to_string(guess) + ")");
    Check(least_shuffled > 0.95 * guess, "with the texts shuffled it never does (" + std::to_string(least_shuffled) + ")");
    // The whole part as one search: 16 rows of 16 items, of which luck finds a third.
    const auto& recalls = m.val_measure_history;
    const auto& shuffled_recalls = shuffled.metrics.val_measure_history;
    if (recalls.size() != static_cast<size_t>(kEpochs) || shuffled_recalls.empty())
        return Check(false, "each epoch has its mean recall");
    std::printf("    mean recall %.3f to %.3f, shuffled %.3f, chance 0.333\n", recalls.front(), recalls.back(),
                shuffled_recalls.back());
    Check(recalls.back() > 0.55f && recalls.back() > shuffled_recalls.back() + 0.15f,
          "each side finds the other among the whole part, and not with the texts shuffled");
    Check(runs::One(run.weights, "log_scale") != runs::One(shuffled.weights, "log_scale"), "the scale is learned");
}

// ------------------------------------------------- no accuracy, no MAE --

void TestNoAccuracy(const std::string& form, const Run& run, const std::vector<std::string>& log,
                    const cyxwiz::TrainingConfiguration& config, const fs::path& folder) {
    std::cout << form << ": the run claims a loss and a recall, and no accuracy\n";
    const auto& m = run.metrics;
    Check(m.accuracy_history.empty() && m.val_accuracy_history.empty() && m.mae_history.empty() &&
              m.val_mae_history.empty() && m.rmse_history.empty() && m.val_rmse_history.empty(),
          "it keeps no accuracies, MAEs or RMSEs an epoch");
    Check(!cyxwiz::IsAccuracy(m.train_accuracy) && !cyxwiz::IsAccuracy(m.val_accuracy) &&
              !cyxwiz::IsAccuracy(m.report_accuracy) && !cyxwiz::IsAccuracy(m.test_accuracy),
          "its last figures hold none either");
    Check(m.measure && m.measure->key == cyxwiz::kMeanRecallKey && m.val_measure.value && m.test_measure.value &&
              !m.train_measure.value && m.train_measure.figures.empty() &&
              std::none_of(m.measure_history.begin(), m.measure_history.end(), [](float v) { return std::isfinite(v); }),
          "Validation and Test have a mean recall (" + m.val_measure.text + ", " + m.test_measure.text +
              "), the Train rows none");
    Check(m.loss_history.size() == static_cast<size_t>(kEpochs) && std::isfinite(m.test_loss) && m.test_loss > 0.0f,
          "its losses are there, the held-out test's too (" + std::to_string(m.test_loss) + ")");
    const auto none = [](const std::vector<float>& values) {
        return !values.empty() && std::none_of(values.begin(), values.end(), [](float a) { return cyxwiz::IsAccuracy(a); });
    };
    Check(none(run.batch_accuracies) && none(run.epoch_accuracies), "the Dashboard is given none, batch or epoch");

    size_t epoch_lines = 0, saved = 0, restored = 0, unnamed = 0;
    std::string claimed;
    for (const std::string& line : log) {
        const bool epoch = line.rfind("Epoch ", 0) == 0;
        epoch_lines += epoch && Has(line, "val_loss=") && Has(line, "/" + std::to_string(kEpochs) + ": loss=") &&
                       Has(line, ", val_mean_recall=") && Has(line, "(16 rows, chance 33.3 %)") &&
                       Has(line, "text -> audio recall@1/5/10=") && Has(line, "audio -> text recall@1/5/10=");
        const bool saves = Has(line, "Best validation checkpoint saved at epoch");
        const bool restores = Has(line, "Restored best checkpoint from epoch");
        saved += saves;
        restored += restores;
        unnamed += (saves || restores) && !Has(line, "(val_mean_recall=");
        const bool figures = epoch || Has(line, "Held-out test metrics") || Has(line, "best");
        if (figures && (Has(line, "acc=") || Has(line, "accuracy") || Has(line, "mae=") || Has(line, ", mean_recall=")))
            claimed += line + "; ";
    }
    Check(epoch_lines == static_cast<size_t>(kEpochs) && claimed.empty(),
          "the log gives each epoch its two losses and Validation's recalls with their chance, and no Train recall (" +
              std::to_string(epoch_lines) + " lines) " + claimed);

    Check(saved > 0 && restored == 1 && unnamed == 0,
          "a best epoch is saved and restored with the recall that chose it (" + std::to_string(saved) + " saved, " +
              std::to_string(restored) + " restored, " + std::to_string(unnamed) + " without it)");

    size_t claims = cyxwiz::IsAccuracy(run.trace.latest_accuracy) ? 1 : 0;
    for (const auto& event : run.trace.recent_events) claims += cyxwiz::IsAccuracy(event.accuracy);
    Check(!run.trace.recent_events.empty() && claims == 0,
          "no event of the run's trace holds an accuracy (" + std::to_string(claims) + " do)");

    // The runs table and its CSV.
    const auto record = cyxwiz::MakeTrainingRunComparisonRecord("pairs", config, m, 1.0f);
    const auto table = cyxwiz::training_dashboard::BuildRunsTable({record}, false);
    // Its percentages are the split's alone ("50/25/25%"): no accuracy has one.
    std::string percentages;
    for (const auto& cell : table.rows.at(0))
        if (Has(cell.text, "%") && !Has(cell.text, "/")) percentages += cell.text + " ";
    Check(record.has_validation_metrics && !cyxwiz::IsAccuracy(record.best_val_accuracy) &&
              !cyxwiz::IsAccuracy(record.final_test_accuracy) && percentages.empty(),
          "the Runs card shows no accuracy " + percentages);
    Check(Has(cyxwiz::TrainingRunComparisonToCsvRow(record), ",,") &&
              cyxwiz::TrainingRunComparisonAccuracyField(record.best_val_accuracy).empty(),
          "its CSV leaves the accuracies empty");

    // The epochs saved with the layer snapshots, and the checkpoints' record.
    const auto saved = cyxwiz::LoadTrainingRunRecord(run.saved_under);
    Check(saved && saved->epochs.size() == static_cast<size_t>(kEpochs) &&
              saved->Metric() == cyxwiz::RunMetric::Unknown && saved->epochs.back().val_loss &&
              !saved->epochs.back().train_metric && !saved->epochs.back().val_metric,
          "the epochs saved with its layer snapshots have no accuracy and no MAE");
    std::string error;
    const auto resume = cyxwiz::RunResumeCheckpoints(folder);
    const auto checkpoint = resume.empty() ? std::nullopt : cyxwiz::OpenCheckpoint(resume.back(), error);
    Check(checkpoint && !cyxwiz::IsAccuracy(checkpoint->Record().val_accuracy) &&
              !cyxwiz::IsAccuracy(checkpoint->Record().train_accuracy),
          "a checkpoint's record has none " + error);
}

bool Same(const std::vector<float>& resumed, const std::vector<float>& straight) {
    const bool exact = cyxwiz::test::TrainingTestDevice().name == "cpu";
    return resumed.size() == straight.size() &&
           std::equal(resumed.begin(), resumed.end(), straight.begin(), [exact](float a, float b) {
               return exact ? a == b : std::fabs(a - b) <= 1e-6 + 1e-5 * std::fabs(b);
           });
}

// Best epoch and early stopping: a run whose recall gets no better (the texts
// shuffled) ends early and gives back the epoch of the highest one, the first of
// equal ones. Resumed one epoch after the best, it ends as it did.
void TestJudgedByRecall(const std::string& form, const Entry& entry, const fs::path& folder) {
    std::cout << form << ": judged by the mean recall of the Validation rows\n";
    auto config = Compiled(form, "shuffled", 30, kBatch);
    config.early_stopping_patience = 3;
    config.save_best_checkpoint = true;
    LogText log;
    const Run run = runs::TrainPairs(entry, config, folder, [&](cyxwiz::TrainingExecutor& executor) {
        executor.SetRunFolder(folder / "run");
        executor.EnableResumeCheckpoints({"shuffled"}, 1000);
    });
    const auto& m = run.metrics;
    const auto& history = m.val_measure_history;
    if (history.empty() || history.size() != m.val_loss_history.size()) return Check(false, "it validated: " + run.Status());
    const auto best = std::max_element(history.begin(), history.end());
    const int best_epoch = static_cast<int>(best - history.begin()) + 1;
    const auto lowest = std::min_element(m.val_loss_history.begin(), m.val_loss_history.end());
    std::printf("    the highest recall at epoch %d, the lowest loss at epoch %d\n", best_epoch,
                static_cast<int>(lowest - m.val_loss_history.begin()) + 1);
    Check(m.terminal_status == "early_stopped" && m.terminal_reason == "validation_mean_recall_plateau_patience_3" &&
              static_cast<int>(history.size()) == best_epoch + 3,
          "it stops 3 epochs after the highest recall: " + std::to_string(history.size()) + " epochs, the best " +
              std::to_string(best_epoch) + ", " + run.Status());
    const size_t at = static_cast<size_t>(best_epoch - 1);
    Check(m.best_val_measure && *m.best_val_measure == *best && m.best_measure_epoch == best_epoch &&
              m.restored_checkpoint_epoch == best_epoch && m.restored_checkpoint_val_loss == m.val_loss_history[at] &&
              !cyxwiz::IsAccuracy(m.restored_checkpoint_val_accuracy),
          "and gives back that epoch's weights, with its loss (" + std::to_string(m.restored_checkpoint_val_loss) +
              ") and no accuracy");

    const std::string after = cyxwiz::TrainingResumeCheckpointName(best_epoch + 2, 0);  // the end of the epoch after it
    const std::string kept = cyxwiz::TrainingBestCheckpointName(best_epoch);
    if (!fs::exists(folder / "run" / after) || !fs::exists(folder / "run" / kept))
        return Check(false, "it kept " + after + " and " + kept);
    fs::create_directories(folder / "resumed");
    for (const std::string& name : {after, kept})
        fs::copy(folder / "run" / name, folder / "resumed" / name, fs::copy_options::recursive);
    const Run resumed = runs::TrainPairs(entry, config, folder, [&](cyxwiz::TrainingExecutor& executor) {
        executor.SetResumeFrom(folder / "resumed" / after);
        executor.EnableResumeCheckpoints({"shuffled"}, 1000);
    });
    const auto& r = resumed.metrics;
    Check(Same(r.val_measure_history, history) && r.terminal_reason == m.terminal_reason &&
              r.best_measure_epoch == best_epoch && r.best_val_measure == m.best_val_measure &&
              r.restored_checkpoint_epoch == best_epoch,
          "resumed after epoch " + std::to_string(best_epoch + 1) + " it keeps the best and stops where it did: " +
              std::to_string(r.val_measure_history.size()) + " epochs, the best " + std::to_string(r.best_measure_epoch) +
              ", " + resumed.Status());
    std::string claimed;
    for (const std::string& line : log.Lines())
        if (Has(line, "acc=") || Has(line, "val_acc") || Has(line, "mae=")) claimed += line + "; ";
    Check(claimed.empty(), "no log line of it names an accuracy or an MAE " + claimed);
}

// ------------------------------------- the losses, counted by hand --

struct Hand {
    double loss = 0.0;
    size_t rows = 0;
    std::vector<size_t> sizes;
    size_t repeated = 0;  // rows whose text another row of the batch has
    // Every row of the part: its two sides, and its text.
    std::array<std::vector<std::vector<double>>, 2> sides;
    std::vector<std::string> texts;
};

// The rows' mean loss of a part: every batch by a loss made for it alone, given
// that batch's own lengths.
Hand ByHand(const Run& run, const Entry& entry, const std::string& form, cyxwiz::BatcherPhase phase, int batch_size) {
    Hand out;
    const auto& config = run.trained->config;
    const auto batcher = runs::PairsBatcher(entry, config, batch_size);
    run.model->SetTraining(false);
    batcher->SetPhase(phase);
    batcher->Reset();
    for (size_t left = batcher->GetNumBatches(); left > 0; --left) {
        const cyxwiz::Batch batch = batcher->GetNextBatch();
        cyxwiz::TrainingStepInput step;
        step.batch = &batch;
        step.size = batch.size;
        const cyxwiz::Tensor pairs = cyxwiz::ForwardStep(*run.model, config, step);
        const cyxwiz::BatchField* text = batch.FindField("text");
        cyxwiz::MatchingPairsLoss fresh(form == "sigmoid" ? cyxwiz::MatchingPairsForm::Sigmoid
                                                          : cyxwiz::MatchingPairsForm::Softmax);
        const size_t steps = text->values.Shape().at(1);
        fresh.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(text->lengths, steps));
        out.loss += static_cast<double>(runs::Floats(fresh.Forward(pairs, text->values)).at(0)) * batch.size;
        out.rows += batch.size;
        out.sizes.push_back(batch.size);
        const cyxwiz::Tensor ids = text->values;
        const int32_t* own = text->lengths.ReadData<int32_t>();
        std::vector<std::string> texts;
        for (size_t r = 0; r < batch.size; ++r) {
            std::string key;
            for (int32_t t = 0; t < own[r]; ++t)
                key += std::to_string(ids.GetDataType() == cyxwiz::DataType::Int64
                                          ? ids.ReadData<int64_t>()[r * steps + static_cast<size_t>(t)]
                                          : ids.ReadData<int32_t>()[r * steps + static_cast<size_t>(t)]) +
                       " ";
            texts.push_back(key);
        }
        for (const auto& key : texts) out.repeated += std::count(texts.begin(), texts.end(), key) > 1;
        out.texts.insert(out.texts.end(), texts.begin(), texts.end());
        const std::vector<float> numbers = runs::Floats(pairs);  // [rows, 2, width]
        const size_t width = numbers.size() / (2 * batch.size);
        for (size_t r = 0; r < batch.size; ++r)
            for (size_t side = 0; side < 2; ++side) {
                const auto first = numbers.begin() + static_cast<std::ptrdiff_t>((2 * r + side) * width);
                out.sides[side].emplace_back(first, first + static_cast<std::ptrdiff_t>(width));
            }
    }
    out.loss /= static_cast<double>(out.rows);
    return out;
}

// The six recalls of the whole part against the run's: each row's scores in
// float64, sorted, equal ones by the row's number, and the place of the first row
// with its text. They are counts of 16 rows, so they must be equal.
void CheckRecalls(const cyxwiz::RunMeasureValue& value, const Hand& hand, const std::string& what) {
    const size_t n = hand.rows;
    double sum = 0.0;
    std::string wrong;
    for (size_t way = 0; way < 2; ++way) {
        std::array<size_t, 3> found{};
        for (size_t row = 0; row < n; ++row) {
            std::vector<double> scores(n);
            for (size_t c = 0; c < n; ++c)
                scores[c] = std::inner_product(hand.sides[way][row].begin(), hand.sides[way][row].end(),
                                               hand.sides[1 - way][c].begin(), 0.0);
            std::vector<size_t> order(n);
            std::iota(order.begin(), order.end(), size_t{0});
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
            size_t place = 0;
            while (hand.texts[order[place]] != hand.texts[row]) ++place;
            for (size_t k = 0; k < found.size(); ++k) found[k] += place < cyxwiz::PairRecallCollector::kFirstRows[k];
        }
        for (size_t k = 0; k < found.size(); ++k) {
            const std::string first = std::to_string(cyxwiz::PairRecallCollector::kFirstRows[k]);
            const std::string key = (way == 0 ? "a_to_b_at_" : "b_to_a_at_") + first;
            const std::string name = (way == 0 ? "text -> audio, recall@" : "audio -> text, recall@") + first;
            const double recall = static_cast<double>(found[k]) / static_cast<double>(n);
            const cyxwiz::RunMeasureFigure* figure = value.Figure(key);
            if (!figure || figure->value != recall || figure->name != name)
                wrong += name + " " + (figure ? figure->text : "missing") + ", by hand " + std::to_string(recall) + "; ";
            sum += recall;
        }
    }
    const std::set<std::string> different(hand.texts.begin(), hand.texts.end());
    Check(value.value && std::fabs(*value.value - sum / 6.0) < 1e-12 && value.Count("rows") == n &&
              value.Count("items") == different.size() && wrong.empty(),
          what + ": the six recalls over the whole part, and their mean: " + value.text + " " + wrong);
}

std::string SizesText(const Hand& hand) {
    std::string text;
    for (const size_t size : hand.sizes) text += (text.empty() ? "" : ", ") + std::to_string(size);
    return text;
}

// Batches of 6: Train ends with one of 2, Validation and Test with one of 4,
// whose texts are shorter than those of the batch before it.
void TestLossesByHand(const std::string& form, const Entry& entry, const fs::path& folder) {
    std::cout << form << ": the validation and Run Test losses, counted by hand\n";
    const auto config = Compiled(form, "repeated", 3, 6);
    const Run run = runs::TrainPairs(entry, config, folder);
    if (!run.Completed() || !run.model) return Check(false, "it trains: " + run.Status());
    const Hand validation = ByHand(run, entry, form, cyxwiz::BatcherPhase::Val, 6);
    const Hand test = ByHand(run, entry, form, cyxwiz::BatcherPhase::Test, 6);
    Check(validation.rows == 16 && validation.sizes.back() == 4 && test.rows == 16 && test.repeated == 2,
          "Validation in batches of " + SizesText(validation) + ", Test in " + SizesText(test) +
              ", two rows of one of its batches the same text");
    // Float32 sums of at most 6 rows' losses of about 1: 1e-5 leaves room for a GPU's own order of adding.
    const auto same = [](double run_loss, double by_hand) { return std::fabs(run_loss - by_hand) < 1e-5 * std::max(1.0, by_hand); };
    Check(same(run.metrics.val_loss_history.back(), validation.loss),
          "the last validation loss is the rows' mean: " + std::to_string(run.metrics.val_loss_history.back()) + " and " +
              std::to_string(validation.loss));
    Check(same(run.metrics.test_loss, test.loss), "the held-out test after the run too: " +
                                                      std::to_string(run.metrics.test_loss) + " and " +
                                                      std::to_string(test.loss));
    CheckRecalls(run.metrics.val_measure, validation, "the last validation");
    CheckRecalls(run.metrics.test_measure, test, "the held-out test");

    cyxwiz::TestExecutor tester(run.trained->config, cyxwiz::AudioTrainingRecipe(entry).make_test);
    tester.SetModel(run.model);
    tester.SetTrainedRun(*run.trained);
    tester.Test(6);
    const auto tested = tester.GetMetrics();
    Check(tested.is_complete && tested.total_samples == 16 && same(tested.test_loss, test.loss),
          "and Run Test's: " + std::to_string(tested.test_loss) + " " + tested.status_message);
    const auto figures = [](const cyxwiz::RunMeasureValue& value) {
        std::vector<std::pair<std::string, double>> out;
        for (const auto& figure : value.figures) out.emplace_back(figure.key, figure.value);
        return out;
    };
    Check(tested.test_measure.value == run.metrics.test_measure.value && tested.test_measure.value &&
              tested.test_measure.text == run.metrics.test_measure.text &&
              figures(tested.test_measure) == figures(run.metrics.test_measure),
          "Run Test gives the figures the run gave for the same part: " + tested.test_measure.text);
    const auto view = cyxwiz::test_report::BuildView(tested, nullptr);
    std::string shown = view.headline + " | " + view.subtitle + " | " + view.note;
    for (const auto& tile : view.tiles) shown += " | " + tile.label + " " + tile.value;
    for (const auto& chip : view.chips) shown += " | " + chip.text;
    for (const auto& tile : view.measure_tiles) shown += " | " + tile.name + " " + tile.value + " (" + tile.detail + ")";
    Check(tested.measure && tested.measure->key == cyxwiz::kMeanRecallKey && view.kind == "matching_pairs" &&
              !tested.Classifies() && !view.classification && Has(view.headline, "Test mean recall ") &&
              Has(shown, "| loss ") && Has(shown, "text -> audio, recall@10 ") && Has(shown, "16 rows, chance ") &&
              !Has(shown, "ccuracy") && !Has(shown, "MAE"),
          "Results > Test shows the recalls with their chance and the loss, no accuracy and no MAE: " + shown);
    Check(tested.rows_note == cyxwiz::kTestPairsNotKept && tested.predictions.empty() &&
              cyxwiz::RowPredictionChoices(tested).empty(),
          "and says why there are no rows: " + tested.rows_note);
    std::string error;
    fs::create_directories(folder);
    const fs::path csv = folder / "test.csv", json = folder / "test.json";
    Check(cyxwiz::WriteTestResultsCsv(tested, csv.string(), &error) &&
              cyxwiz::WriteTestResultsJson(tested, json.string(), &error),
          "the results are written " + error);
    const std::string written = FileText(csv) + FileText(json);
    Check(Has(written, "matching_pairs") && !Has(written, "accuracy") && !Has(written, "Accuracy") && !Has(written, "mae"),
          "the files name the task and hold no accuracy or MAE");
    for (const char* held : {"\"mean_recall\":", "\"mean_recall_a_to_b_at_1\":", "\"mean_recall_b_to_a_at_10\":",
                             "\"mean_recall_chance\":", "\"mean_recall_rows\":", "\"mean_recall_items\":",
                             "Mean recall,", "\"text -> audio, recall@5\",", "Chance,"})
        Check(Has(written, held), std::string("the files hold ") + held);
}

// Which rows are the same item: the batcher numbers the texts once, and the loss
// compares the texts themselves on the device. Rows of numbers drawn here, not a
// model's, scored twice: every row's loss must be the same, the last batch's too,
// and a number of its own for each row must change it where a text repeats.
void TestItemNumbers(const Entry& entry) {
    std::cout << "the batcher's numbers of the same items\n";
    const auto config = Compiled("softmax", "repeated", 1, 6);
    const auto batcher = runs::PairsBatcher(entry, config, 6);
    std::mt19937 random(3);
    std::vector<int64_t> all_rows;
    for (const auto phase : {cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        const std::string part = phase == cyxwiz::BatcherPhase::Val ? "Validation" : "Test";
        batcher->SetPhase(phase);
        batcher->Reset();
        size_t last = 0, unlike = 0, told_apart = 0;
        for (size_t left = batcher->GetNumBatches(); left > 0; --left) {
            const cyxwiz::Batch batch = batcher->GetNextBatch();
            const size_t n = last = batch.size;
            all_rows.insert(all_rows.end(), batch.row_ids.begin(), batch.row_ids.end());
            std::vector<int32_t> items;
            std::string error;
            if (!batcher->ItemNumbersAtRows("text", batch.row_ids, items, error) || items.size() != n)
                return Check(false, "the rows of a batch have numbers: " + error);
            std::vector<float> numbers(n * 2 * 4);
            for (float& v : numbers) v = static_cast<float>(random() % 2001) / 1000.0f - 1.0f;
            const cyxwiz::Tensor pairs({n, 2, 4}, numbers.data());
            const cyxwiz::BatchField* text = batch.FindField("text");
            const auto losses = [&](const cyxwiz::Tensor& same, std::shared_ptr<const cyxwiz::SequenceLengths> lengths) {
                cyxwiz::MatchingPairsLoss loss(cyxwiz::MatchingPairsForm::Softmax, cyxwiz::Reduction::None);
                loss.SetSequenceLengths(std::move(lengths));
                return runs::Floats(loss.Forward(pairs, same));
            };
            std::vector<int32_t> own(n);
            std::iota(own.begin(), own.end(), 0);
            const std::vector<float> by_text = losses(
                text->values, std::make_shared<const cyxwiz::SequenceLengths>(text->lengths, text->values.Shape().at(1)));
            const std::vector<float> by_number = losses(cyxwiz::Tensor({n}, items.data(), cyxwiz::DataType::Int32), nullptr);
            const std::vector<float> by_row = losses(cyxwiz::Tensor({n}, own.data(), cyxwiz::DataType::Int32), nullptr);
            for (size_t r = 0; r < n; ++r) {
                unlike += by_text[r] != by_number[r];
                told_apart += by_number[r] != by_row[r];
            }
        }
        // The two rows of one text lie in Test's last batch.
        Check(last == 4 && unlike == 0 && told_apart == (part == "Test" ? 2u : 0u),
              part + ": every row's loss is the same by number and by text (" + std::to_string(unlike) + " are not), and " +
                  std::to_string(told_apart) + " rows share their item");
    }
    std::vector<int32_t> items;
    std::string error;
    const bool numbered = batcher->ItemNumbersAtRows("text", all_rows, items, error);
    Check(numbered && items.size() == 32 && std::set<int32_t>(items.begin(), items.end()).size() == 31,
          "the numbers hold across the batches: 32 rows, 31 items " + error);
    error.clear();
    Check(!batcher->ItemNumbersAtRows("speaker", all_rows, items, error) && Has(error, "not the speaker"),
          "another part has no such numbers: " + error);
    error.clear();
    Check(!batcher->ItemNumbersAtRows("text", {static_cast<int64_t>(runs::kRows)}, items, error) && !error.empty(),
          "a row that is not in the set has none: " + error);
}

// ------------------------------------------------------ stop and resume --

std::string Differing(const runs::Weights& resumed, const runs::Weights& straight) {
    std::string names;
    for (const auto& [name, values] : straight) {
        const auto found = resumed.find(name);
        if (found == resumed.end() || !Same(found->second, values)) names += name + " ";
    }
    return names;
}

// Everything a checkpoint would continue from: the weights, and the optimizer's
// tensors under "optimizer/".
runs::Weights StateIn(const fs::path& checkpoint, const cyxwiz::TrainingConfiguration& config, int& steps) {
    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(checkpoint, error);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    cyxwiz::TrainingCheckpointState state;
    cyxwiz::OptimizerState exported;
    if (!view || !built.ok() || !built.optimizer ||
        !view->LoadTrainingState(*built.model, *built.optimizer, state, error) ||
        !built.optimizer->ExportState(exported, error)) {
        Check(false, checkpoint.filename().string() + " reads back: " + error + built.error_message);
        return {};
    }
    runs::Weights out = runs::WeightsOf(*built.model);
    for (const auto& [name, tensor] : exported.tensors) {
        // Its settings and step counts are whole numbers, its moments are not.
        if (tensor.GetDataType() == cyxwiz::DataType::Int32) {
            const int32_t* whole = tensor.ReadData<int32_t>();
            std::vector<float>& values = out["optimizer/" + name];
            for (size_t i = 0; i < tensor.NumElements(); ++i) values.push_back(static_cast<float>(whole[i]));
        } else {
            out["optimizer/" + name] = runs::Floats(tensor);
        }
    }
    steps = exported.step_count;
    return out;
}

void TestResumes(const std::string& form, const Entry& entry, const Run& straight, const fs::path& work) {
    std::cout << form << ": stopped and resumed\n";
    // Epoch 3 after its second step, and the end of epoch 2.
    std::string inside, boundary;
    const auto kept = cyxwiz::RunResumeCheckpoints(work / "straight");
    for (const fs::path& path : kept) {
        const std::string name = path.filename().string();
        if (name == cyxwiz::TrainingResumeCheckpointName(3, 0)) boundary = name;
        else if (name.rfind("resume-0003-", 0) == 0 && inside.empty()) inside = name;
    }
    Check(!inside.empty() && !boundary.empty(), "the run kept a checkpoint inside epoch 3 and one after epoch 2");
    if (inside.empty() || boundary.empty()) return;
    // The last checkpoint of each run, the same moment of both.
    const std::string last = kept.back().filename().string();
    auto config = Compiled(form, "pairs", kEpochs, kBatch);
    int straight_steps = 0;
    const runs::Weights straight_state = StateIn(kept.back(), straight.trained->config, straight_steps);
    size_t moments = 0;
    for (const auto& [name, values] : straight_state)
        if (name.rfind("optimizer/", 0) == 0 && (Has(name, "log_scale") || Has(name, "bias")) && Has(name, "moment"))
            moments += std::any_of(values.begin(), values.end(), [](float v) { return v != 0.0f; });
    // Two each of the scale, the two Dense layers' biases and, for Sigmoid, the pairs' bias.
    Check(moments == (form == "sigmoid" ? 8u : 6u),
          "the optimizer keeps moments of the scale (" + std::to_string(moments) + " of it and the biases)");
    for (const std::string& name : {inside, boundary}) {
        const fs::path folder = work / ("from-" + name);
        fs::create_directories(folder);
        fs::copy(work / "straight" / name, folder / name, fs::copy_options::recursive);
        const Run resumed = runs::TrainPairs(entry, config, folder, [&](cyxwiz::TrainingExecutor& executor) {
            executor.SetResumeFrom(folder / name);
            executor.EnableResumeCheckpoints({"pairs"}, 1000, 2);
        });
        const std::string differ = Differing(resumed.weights, straight.weights);
        Check(resumed.Completed() && resumed.metrics.resume_exact && !straight.weights.empty() && differ.empty(),
              "from " + name + " it ends with the straight run's weights " + differ + resumed.Status() +
                  resumed.metrics.resume_not_exact_reason);
        Check(Same(resumed.metrics.loss_history, straight.metrics.loss_history) &&
                  Same(resumed.metrics.val_loss_history, straight.metrics.val_loss_history) &&
                  Same(resumed.metrics.val_measure_history, straight.metrics.val_measure_history) &&
                  resumed.metrics.best_val_measure == straight.metrics.best_val_measure &&
                  resumed.metrics.accuracy_history.empty() && resumed.metrics.mae_history.empty(),
              "and with its losses, recalls and best recall, still without an accuracy");
        int steps = 0;
        const runs::Weights state = fs::exists(folder / last) ? StateIn(folder / last, config, steps) : runs::Weights{};
        const std::string state_differs = Differing(state, straight_state);
        Check(state.size() == straight_state.size() && !state.empty() && state_differs.empty() && steps == straight_steps,
              "its last checkpoint holds the same weights and optimizer state (" + std::to_string(state.size()) +
                  " tensors, step " + std::to_string(steps) + ") " + state_differs);
    }
}

void TestForm(const std::string& form, const Entry& pairs, const Entry& shuffled, const Entry& repeated,
              const fs::path& work) {
    const auto config = Compiled(form, "pairs", kEpochs, kBatch);
    Run straight;
    std::vector<std::string> log;
    {
        LogText text;
        straight = runs::TrainPairs(pairs, config, work / "straight", [&](cyxwiz::TrainingExecutor& executor) {
            cyxwiz::TrainingExecutor::LayerSnapshotSchedule snapshots;
            snapshots.every_epochs = kEpochs;
            snapshots.source_count = 4;
            executor.EnableLayerSnapshots(std::move(snapshots));
            executor.SetRunFolder(work / "straight");
            executor.EnableResumeCheckpoints({"pairs"}, 1000, 2);
        });
        log = text.Lines();
    }
    const Run chance = runs::TrainPairs(shuffled, Compiled(form, "shuffled", kEpochs, kBatch), work / "shuffled");
    TestLearns(form, straight, chance);
    if (!straight.Completed()) return;
    TestNoAccuracy(form, straight, log, config, work / "straight");
    TestJudgedByRecall(form, shuffled, work / "judged");
    TestLossesByHand(form, repeated, work / "by_hand");
    TestResumes(form, pairs, straight, work);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_matching_pairs_training")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path root =
        fs::temp_directory_path() / ("cyxwiz_matching_pairs_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    const cyxwiz::ScopedDebugRunRootOverrideForTesting saved_runs(root / "saved_runs");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry pairs = runs::WritePairs(root / "pairs");
        const Entry shuffled = runs::WritePairs(root / "shuffled", true);
        const Entry repeated = runs::WritePairs(root / "repeated", false, true);
        const runs::Registered a("pairs", pairs), b("shuffled", shuffled), c("repeated", repeated);
        TestItemNumbers(repeated);
        for (const std::string form : {"softmax", "sigmoid"}) TestForm(form, pairs, shuffled, repeated, root / form);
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
    std::printf("test_matching_pairs_training: %lld ms\n", static_cast<long long>(ms));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
