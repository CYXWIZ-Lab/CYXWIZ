// A run's own measure (run_measure.h): one mechanism for the C-index of a
// time-to-event run and every other measure. Its words (value, sign, unit,
// none), its direction, its log lines, its Dashboard cards and test line, its
// Run Test tiles and export, and its place in a resume checkpoint and in an
// exported model's training history, checked on three measures: the C-index
// (as time-to-event runs show it), one in dB shown instead of accuracy, and
// one where lower is better, measured on the validation part alone and shown
// beside accuracy. Then the SI-SDR gain itself
// (sound_gain.h): its value on a batch worked out by hand here, the clips it
// leaves out, and its words on every screen; and the mean recall of a run that
// learns matching pairs (pair_recall_collector.h), of four rows placed by hand.

#include "computation_truth/test_device_selection.h"
#include "../src/core/run_measure.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/executable_model.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_exporter.h"
#include "../src/core/model_importer.h"
#include "../src/core/noise_removal.h"
#include "../src/core/pair_recall_collector.h"
#include "../src/core/sound_gain.h"
#include "../src/core/test_results_export.h"
#include "../src/core/test_results_presentation.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_dashboard_presentation.h"
#include "../src/core/training_executor.h"

#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequential.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace td = cyxwiz::training_dashboard;
using namespace cyxwiz;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << std::endl;
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::string Slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// In dB, higher is better, instead of accuracy, with a chart of its own.
RunMeasure Gain() {
    RunMeasure m;
    m.key = "gain";
    m.name = "Gain";
    m.unit = "dB";
    m.decimals = 1;
    m.sign = true;
    m.chart_title = "Gain (dB)";
    m.val_what = "The gain of the validation clips";
    m.val_about = "how much closer they are.";
    m.train_what = "The gain of the training clips";
    m.train_about = "each clip as its batch trained.";
    m.test_about = "0 dB means the model did nothing useful.";
    m.none_card = "no clips";
    m.none_test = "no clips";
    m.none_header = "(no clip)";
    m.none_log = "none";
    return m;
}

// A share kept as a fraction and shown in percent, lower is better, beside
// accuracy, of the validation part alone.
RunMeasure ErrorRate() {
    RunMeasure m;
    m.key = "err";
    m.name = "Error rate";
    m.unit = "%";
    m.scale = 100.0;
    m.decimals = 1;
    m.higher_is_better = false;
    m.instead_of_accuracy = false;
    m.val_what = "The error rate of the validation pairs";
    m.val_about = "lower is better.";
    m.none_test = "no pairs";
    m.none_log = "none";
    return m;
}

RunMeasureValue Value(const RunMeasure& measure, double value, const std::string& more = "") {
    RunMeasureValue v;
    v.value = value;
    v.text = MeasureText(measure, value) + more;
    return v;
}

void CheckWords() {
    const RunMeasure c = CIndexMeasure(), gain = Gain(), err = ErrorRate();
    Check(MeasureText(c, 0.7184) == "0.718" && FineMeasureText(c, 0.7184) == "0.7184", "the C-index: 3 and 4 decimals");
    Check(MeasureText(gain, 9.46) == "+9.5 dB" && MeasureText(gain, -0.26) == "-0.3 dB",
          "a signed value in dB: " + MeasureText(gain, 9.46) + ", " + MeasureText(gain, -0.26));
    Check(MeasureText(err, 0.094) == "9.4 %", "a fraction in percent: " + MeasureText(err, 0.094));
    Check(MeasureChangeText(gain, -1.24) == "1.2 dB" && MeasureChangeText(c, 0.021) == "0.0210" &&
              MeasureChangeText(err, -0.014) == "1.4 points",
          "a change without its sign, of percent in points: " + MeasureChangeText(gain, -1.24) + ", " +
              MeasureChangeText(c, 0.021) + ", " + MeasureChangeText(err, -0.014));
    Check(BetterMeasure(c, 0.8, 0.7) && !BetterMeasure(c, 0.7, 0.8) && BetterMeasure(err, 0.1, 0.2) &&
              !BetterMeasure(err, 0.2, 0.1) && !BetterMeasure(err, 0.1, 0.1),
          "better is higher for the one and lower for the other, never equal");
    Check(BecomesBest(gain, -2.0, std::nullopt) && BecomesBest(gain, 4.8, 4.7f) && !BecomesBest(gain, 4.6, 4.7f) &&
              BecomesBest(err, 0.1, 0.2f) && !BecomesBest(err, 0.3, 0.2f) && !BecomesBest(gain, 4.7f, 4.7f),
          "an epoch becomes the best: the first one, then a better one");
    Check(!BecomesBest(gain, std::nullopt, std::nullopt) &&
              !BecomesBest(gain, std::numeric_limits<double>::quiet_NaN(), std::nullopt),
          "never an epoch with nothing to measure");
    const RunMeasureValue tested = Value(err, 0.094, " (threshold 0.37, 7140 pairs)");
    Check(MeasureLogWords(err, nullptr, &tested) == ", val_err=9.4 % (threshold 0.37, 7140 pairs)",
          "beside other figures: " + MeasureLogWords(err, nullptr, &tested));
    const RunMeasureValue nothing;
    Check(MeasureLogWords(err, &nothing, &tested) == MeasureLogWords(err, nullptr, &tested),
          "a part without words is left out");
    // The C-index's log words: the short line's number, none as -1.
    RunMeasureValue ci = Value(c, 0.71842);
    Check(MeasureLogText(c, ci) == "0.7184" && MeasureLogText(c, nothing) == "-1.0000",
          "the C-index in the short log line: " + MeasureLogText(c, ci) + ", " + MeasureLogText(c, nothing));
    Check(MeasureLogText(gain, Value(gain, 9.46)) == "+9.5 dB" && MeasureLogText(gain, nothing) == "none",
          "a gain in the short log line");
    Check(MeasureHeaderWords(c, nothing) == "C-index (no comparable pair)" &&
              MeasureHeaderWords(gain, Value(gain, 8.2)) == "Gain +8.2 dB",
          "the Dashboard's test line");
    RunMeasureValue counted;
    RunMeasureFigure figure;
    figure.key = "pairs";
    figure.value = 7140.0;
    counted.figures.push_back(figure);
    Check(counted.Count("pairs") == 7140 && counted.Count("other") == 0 && counted.Figure("pairs") && !counted.Figure("other"),
          "a figure by its key");
}

const td::Card* Find(const std::vector<td::Card>& cards, const std::string& id) {
    for (const auto& card : cards)
        if (card.id == id) return &card;
    return nullptr;
}

td::RunFacts Facts(const RunMeasure& what, std::vector<double> train, std::vector<double> val) {
    td::RunFacts f;
    f.training = true;
    td::RunFacts::Measure m;
    m.what = std::make_shared<const RunMeasure>(what);
    for (size_t i = 0; i < train.size(); ++i) {
        m.train.x.push_back(static_cast<double>(i + 1));
        m.train.y.push_back(train[i]);
    }
    for (size_t i = 0; i < val.size(); ++i) {
        m.val.x.push_back(static_cast<double>(i + 1));
        m.val.y.push_back(val[i]);
    }
    f.measure = std::make_shared<const td::RunFacts::Measure>(std::move(m));
    return f;
}

// The measure of the facts, to change.
td::RunFacts::Measure& Edit(td::RunFacts& f) {
    auto copy = std::make_shared<td::RunFacts::Measure>(*f.measure);
    f.measure = copy;
    return *copy;
}

void CheckDashboard() {
    const double none = std::numeric_limits<double>::quiet_NaN();
    {
        // The C-index's cards, as time-to-event runs have shown them.
        td::RunFacts f = Facts(CIndexMeasure(), {0.61, 0.65}, {0.700, 0.721});
        Edit(f).latest_val = Value(CIndexMeasure(), 0.721, " (A 0.733, B 0.709)");
        Edit(f).latest_val.qualifier = "mean of 2 strata";
        Edit(f).best_epoch = 2;
        Edit(f).best = 0.721;
        for (const char* key : {"batches", "batches_without_event"}) {
            RunMeasureFigure figure;
            figure.key = key;
            figure.value = std::string(key) == "batches" ? 4.0 : 1.0;
            Edit(f).latest_train.figures.push_back(figure);
        }
        const auto cards = td::BuildCards(f);
        const td::Card* val = Find(cards, "##kpi_val_c_index");
        Check(val && val->label == "Validation C-index (mean of 2 strata)" && val->value == "0.721" &&
                  val->line2 == "0.721 best, epoch 2" && val->direction == 1 && val->change_tone == td::Tone::Good &&
                  Contains(val->change, "0.0210"),
              "the validation C-index card: " + (val ? val->label + " | " + val->value + " | " + val->line2 + " | " + val->change : "none"));
        Check(val && Contains(val->tooltip, "Harrell's C-index of the validation rows after epoch 2: the share") &&
                  Contains(val->tooltip, "0.721 (A 0.733, B 0.709)") &&
                  Contains(val->tooltip, "The best checkpoint is the epoch with the highest validation C-index."),
              "its hover: " + (val ? val->tooltip : "none"));
        const td::Card* train = Find(cards, "##kpi_train_c_index");
        Check(train && train->label == "Train C-index" && train->value == "0.650" &&
                  Contains(train->tooltip, "Harrell's C-index of the training rows in epoch 2, each row scored"),
              "the train C-index card");
        const td::Card* events = Find(cards, "##kpi_no_event");
        Check(events && events->value == "1 of 4", "the batches without an event");
        Check(!Find(cards, "##kpi_acc"), "no accuracy card beside the C-index");
        Edit(f).val.y.back() = none;
        const auto empty_cards = td::BuildCards(f);
        const td::Card* no_pairs = Find(empty_cards, "##kpi_val_c_index");
        Check(no_pairs && no_pairs->value == "no pairs", "an epoch without a comparable pair");
    }
    {
        // Lower is better, beside accuracy, no training values: a fall is good.
        td::RunFacts f = Facts(ErrorRate(), {none, none, none}, {0.20, none, 0.15});
        f.latest_accuracy_point = td::Point{0.5, 50.0};
        Edit(f).best_epoch = 3;
        Edit(f).best = 0.15;
        const auto cards = td::BuildCards(f);
        const td::Card* val = Find(cards, "##kpi_val_err");
        Check(val && val->value == "15.0 %" && val->direction == -1 && val->change_tone == td::Tone::Good &&
                  Contains(val->change, "5.0 points") && Contains(val->tooltip, "the lowest validation error rate"),
              "a lower error rate is better, against the last epoch that had one: " +
                  (val ? val->value + " | " + val->change + " | " + val->tooltip : "none"));
        Check(!Find(cards, "##kpi_train_err") && !Find(cards, "##kpi_no_event"), "no training card without training values");
        Check(Find(cards, "##kpi_acc"), "accuracy stays beside it");
    }
    Check(td::MeasureCurveName(CIndexMeasure(), true) == "Val C-index" && td::MeasureCurveName(Gain(), true) == "Validation" &&
              td::MeasureCurveName(Gain(), false) == "Train",
          "the curves' names, in Custom Metrics and in a chart of their own");
    // The header: the test line and how the run ended.
    td::RunFacts done;
    done.last_executed_epoch = 6;
    done.total_epochs = 10;
    done.total_seconds = 60.0;
    td::HeaderFacts h;
    h.terminal_status = "early_stopped";
    h.terminal_reason = "validation_gain_plateau_patience_3";
    h.has_test = true;
    h.classification = false;
    h.test_loss = -8.125;
    h.measure = std::make_shared<const RunMeasure>(Gain());
    h.test_measure = Value(Gain(), 8.2);
    td::Header head = td::BuildHeader(done, h);
    Check(head.test == "Held-out test: Gain +8.2 dB, loss -8.1250", "the held-out test: " + head.test);
    Check(head.outcome == "Stopped early: the validation gain did not improve for 3 epochs.", "the outcome: " + head.outcome);
    h.measure = std::make_shared<const RunMeasure>(ErrorRate());
    h.test_measure = Value(ErrorRate(), 0.098);
    h.classification = true;
    h.test_accuracy = 0.5;
    head = td::BuildHeader(done, h);
    Check(head.test == "Held-out test: accuracy 50.00%, loss -8.1250, Error rate 9.8 %", "beside accuracy: " + head.test);
}

TestingMetrics Tested(const RunMeasure& what, double value) {
    TestingMetrics m;
    m.is_complete = true;
    m.total_samples = 1200;
    m.test_loss = -8.1f;
    m.measure = std::make_shared<const RunMeasure>(what);
    m.test_measure = Value(what, value);
    m.test_measure.detail = "mean of 1200 clips";
    RunMeasureFigure before;
    before.key = "before";
    before.value = 4.9;
    before.name = "Before the model";
    before.text = "4.9 dB";
    before.detail = "the noisy clips";
    RunMeasureFigure count;  // no name: not shown
    count.key = "clips";
    count.value = 1200.0;
    m.test_measure.figures = {before, count};
    return m;
}

void CheckRunTest() {
    const TestingMetrics m = Tested(Gain(), 8.2);
    const TestingMetrics earlier = Tested(Gain(), 6.0);
    const test_report::View v = test_report::BuildView(m, &earlier);
    Check(v.headline == "Test gain +8.2 dB" && !v.classification && v.classes.empty(), "the headline: " + v.headline);
    Check(v.measure_tiles.size() == 2 && v.measure_tiles[0].name == "Gain" && v.measure_tiles[0].value == "+8.2 dB" &&
              v.measure_tiles[0].detail == "mean of 1200 clips" && v.measure_tiles[1].name == "Before the model" &&
              v.measure_tiles[1].value == "4.9 dB" && v.measure_tiles[1].detail == "the noisy clips",
          "the tiles: the value and each named figure");
    Check(v.note == "0 dB means the model did nothing useful.", "the sentence: " + v.note);
    const auto row = [](const test_report::View& view, const std::string& name) {
        for (const auto& r : view.comparison)
            if (r.metric == name) return r;
        return test_report::ComparisonRow{};
    };
    const auto gain = row(v, "Gain");
    Check(gain.previous == "+6.0 dB" && gain.latest == "+8.2 dB" && gain.change == "+2.2 dB" &&
              gain.change_tone == test_report::Tone::Ok,
          "the comparison: " + gain.previous + " " + gain.latest + " " + gain.change);
    Check(row(v, "Accuracy").metric.empty(), "no accuracy in the comparison");
    // Lower is better, beside accuracy.
    const TestingMetrics worse = Tested(ErrorRate(), 0.12), better = Tested(ErrorRate(), 0.10);
    const test_report::View e = test_report::BuildView(worse, &better);
    Check(row(e, "Error rate").change == "+2.0 points" && row(e, "Error rate").change_tone == test_report::Tone::Warning &&
              !row(e, "Accuracy").metric.empty() && Contains(e.headline, "Accuracy"),
          "a higher error rate is worse, and accuracy stays: " + row(e, "Error rate").change);

    const fs::path dir = fs::temp_directory_path() / "cyxwiz_run_measure";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    std::string error;
    Check(WriteTestResultsCsv(m, (dir / "t.csv").string(), &error), "csv: " + error);
    const std::string csv = Slurp(dir / "t.csv");
    Check(Contains(csv, "\nGain,8.2\n") && Contains(csv, "\nGain (text),+8.2 dB\n") &&
              Contains(csv, "\nBefore the model,4.9\n") && !Contains(csv, "Accuracy"),
          "the results CSV: " + csv);
    Check(WriteTestResultsJson(m, (dir / "t.json").string(), &error), "json: " + error);
    const auto j = nlohmann::json::parse(Slurp(dir / "t.json"), nullptr, false);
    Check(j.is_object() && j.value("gain", 0.0) == 8.2 && j.value("gain_text", "") == "+8.2 dB" &&
              j.value("gain_before", 0.0) == 4.9 && !j.contains("gain_clips") && !j.contains("accuracy"),
          "the results JSON: " + j.dump());
    fs::remove_all(dir, ec);
}

// The measure in a resume checkpoint: under its own key, an epoch without a
// value as null, and a file from before the measures had names.
void CheckCheckpoint() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_run_measure_checkpoint";
    std::error_code ec;
    fs::remove_all(dir, ec);
    auto network = std::make_shared<SequentialModel>();
    network->Add<LinearModule>(2, 1);
    SequentialExecutableModel model(network);
    const SGDOptimizer optimizer(0.1);
    const float none = std::numeric_limits<float>::quiet_NaN();
    TrainingCheckpointState state;
    state.identity.run_id = "run-measure";
    state.runtime.completed_epoch = 3;
    state.runtime.loss_history = {-1.0f, -2.0f, -3.0f};
    state.runtime.validated_epochs = {1, 2, 3};
    state.runtime.val_loss_history = {-1.5f, -2.5f, -2.0f};
    state.runtime.measure = "err";
    state.runtime.best_val_measure = 0.125f;
    state.runtime.measure_history = {none, none, none};
    state.runtime.val_measure_history = {0.25f, none, 0.125f};
    state.runtime.best_measure_table = std::make_shared<const RunMeasureTable>(RunMeasureTable{
        "Recall", "row", {"first 1"}, {{"a -> b", {"50.0 %"}}, {"b -> a", {"25.0 %"}}}, {"Chance", {"10.0 %"}}, "about", "warning", 0.1});
    state.runtime.learned_histories = {{"scale", {14.25f, none, 16.5f, 17.0f}}};
    state.runtime.best = TrainingBestRecord{"best-0001", "run-measure-best-0001", "0", 1, -1.5f};
    std::string error;
    Check(SaveTrainingCheckpoint(dir, CheckpointKind::Resume, model, optimizer, state, error), "it is saved: " + error);
    const auto j = nlohmann::json::parse(Slurp(dir / "runtime.json"), nullptr, false);
    Check(j.is_object() && j.value("measure", "") == "err" && j["early_stopping"].value("best_val_err", 0.0) == 0.125 &&
              j["histories"]["val_err"].size() == 3 && j["histories"]["val_err"][1].is_null() &&
              !j["histories"].contains("c_index"),
          "the file keeps the measure under its key");
    const auto opened = OpenCheckpoint(dir, error);
    Check(opened.has_value(), "it opens: " + error);
    if (opened) {
        const TrainingResumeRuntime& r = opened->Runtime();
        Check(r.measure == "err" && r.best_val_measure == 0.125f && r.val_measure_history.size() == 3 &&
                  r.val_measure_history[0] == 0.25f && std::isnan(r.val_measure_history[1]) &&
                  r.val_measure_history[2] == 0.125f && std::isnan(r.measure_history[0]),
              "and gives it back, an epoch without a value included");
        Check(r.validated_epochs == state.runtime.validated_epochs, "and the epochs that validated");
        Check(r.val_loss_history == state.runtime.val_loss_history, "losses below 0 come back");
        const auto& table = r.best_measure_table;
        Check(table && table->title == "Recall" && table->row_title == "row" && table->columns == std::vector<std::string>{"first 1"} &&
                  table->rows.size() == 2 && table->rows[1].name == "b -> a" && table->rows[1].cells[0] == "25.0 %" &&
                  table->chance.name == "Chance" && table->chance.cells[0] == "10.0 %" && table->chance_value == 0.1 &&
                  table->about == "about" &&
                  table->warning == "warning",
              "the best epoch's table comes back");
        const auto scale = r.learned_histories.find("scale");
        Check(r.learned_histories.size() == 1 && scale != r.learned_histories.end() && scale->second.size() == 4 &&
                  scale->second[0] == 14.25f && std::isnan(scale->second[1]) && scale->second[3] == 17.0f,
              "and the learned numbers, an epoch without one included");
        // What a checkpoint loaded for testing says of its epoch and its run.
        const CheckpointMetadata& record = opened->Record();
        Check(record.measure == "err" && record.val_measure == 0.125f && record.best_val_measure == 0.125f &&
                  record.val_measure_history.size() == 3 && record.measure_history.size() == 3 && record.best_epoch == 1,
              "its record names the measure, the epoch's validation value and the run's best epoch");
    }
    fs::remove_all(dir, ec);
    // A run without a measure: no key for one. A best checkpoint is of its own epoch.
    state.runtime.measure.clear();
    state.runtime.best_val_measure.reset();
    state.runtime.measure_history.clear();
    state.runtime.val_measure_history.clear();
    state.runtime.best_measure_table.reset();
    state.runtime.learned_histories.clear();
    Check(SaveTrainingCheckpoint(dir, CheckpointKind::Best, model, optimizer, state, error), "a plain run: " + error);
    const auto plain = OpenCheckpoint(dir, error);
    Check(plain && plain->Runtime().measure.empty() && !plain->Runtime().best_val_measure &&
              plain->Record().measure.empty() && !plain->Record().val_measure && plain->Record().best_epoch == 3 &&
              !plain->Runtime().best_measure_table && plain->Runtime().learned_histories.empty(),
          "a run without a measure has none in its checkpoint: " + error);
    fs::remove_all(dir, ec);
}

// The best epoch of a run that kept no best checkpoint, from its histories.
void CheckBestEpochSoFar() {
    TrainingResumeRuntime run;
    run.completed_epoch = 3;
    run.validated_epochs = {1, 2, 3};
    run.val_loss_history = {-1.5f, -2.5f, -2.5f};
    Check(BestEpochSoFar(run) == 0, "no best yet: not known");
    run.best_val_loss_set = true;
    run.best_val_loss = -2.5f;
    Check(BestEpochSoFar(run) == 2, "the first epoch of the lowest validation loss");
    run.measure = kCIndexKey;
    run.val_measure_history = {0.5625f, std::numeric_limits<float>::quiet_NaN(), 0.71875f};
    Check(BestEpochSoFar(run) == 0, "a run judged by its measure, without its best value: not known");
    run.best_val_measure = 0.71875f;
    Check(BestEpochSoFar(run) == 3, "a run judged by its measure: the measure's epoch, not the loss's");
    run.completed_epoch = 8;
    run.validated_epochs = {2, 5, 7};
    Check(BestEpochSoFar(run) == 7, "validated after epochs 2, 5 and 7: the third value is epoch 7's");
    run.best = TrainingBestRecord{"best-0004", "run-best-0004", "0", 4, -2.5f};
    Check(BestEpochSoFar(run) == 4, "a kept best checkpoint names it");
}

// The training history in an exported model: the epoch the run judged best and
// what judged it (its own measure, else the validation loss, else the training
// loss), not the epoch of the lowest training loss for every run.
void CheckExportedHistory() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_run_measure_history";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    SequentialModel model;
    model.Add<LinearModule>(2, 1);
    ExportOptions options;
    options.include_optimizer_state = false;
    const auto exported = [&](const TrainingMetrics& metrics, const std::string& name) {
        const std::string path = (dir / (name + ".cyxmodel")).string();
        ModelExporter exporter;
        const ExportResult result = exporter.ExportCyxModel(model, nullptr, &metrics, "{\"nodes\":[]}", path, options);
        Check(result.success, name + " is exported: " + result.error_message);
        ModelImporter importer;
        const auto history = importer.ExtractHistory(path);
        Check(history.has_value(), name + ": its training history is read back");
        return history.value_or(TrainingHistory{});
    };
    const float none = std::numeric_limits<float>::quiet_NaN();
    // The lowest training loss is epoch 4's, the lowest validation loss epoch
    // 2's, the highest C-index epoch 3's; epoch 2 had no pair to compare.
    TrainingMetrics run;
    run.current_epoch = run.last_executed_epoch = 4;
    run.loss_history = {4.5f, 4.25f, 4.0f, 3.75f};
    run.val_loss_history = {4.5f, 4.125f, 4.25f, 4.375f};
    run.measure = std::make_shared<const RunMeasure>(CIndexMeasure());
    run.measure_history = {0.5f, 0.625f, 0.75f, 0.8125f};
    run.val_measure_history = {0.5625f, none, 0.71875f, 0.6875f};
    run.best_val_measure = 0.71875f;
    run.best_measure_epoch = 3;
    TrainingHistory h = exported(run, "c_index");
    Check(h.best_by == "val_c_index" && h.best_epoch == 3 && h.best_val_measure == 0.71875f,
          "the best epoch is the one the C-index chose: " + h.best_by + ", epoch " + std::to_string(h.best_epoch));
    Check(h.measure == "c_index" && h.measure_history == run.measure_history && h.val_measure_history.size() == 4 &&
              std::isnan(h.val_measure_history[1]) && h.val_measure_history[2] == 0.71875f &&
              h.val_loss_history == run.val_loss_history && h.best_loss == 3.75f,
          "the C-index of every epoch is in the history, one without a pair included");
    // No epoch had a pair: the measure judged none, and no other figure stands in.
    TrainingMetrics unjudged = run;
    unjudged.val_measure_history = {none, none, none, none};
    unjudged.best_val_measure.reset();
    unjudged.best_measure_epoch = 0;
    h = exported(unjudged, "unjudged");
    Check(h.best_by == "val_c_index" && h.best_epoch == 0 && !h.best_val_measure,
          "no epoch was judged: " + h.best_by + ", epoch " + std::to_string(h.best_epoch));
    // A measure beside the loss that does not judge the run.
    TrainingMetrics beside = run;
    RunMeasure rate = ErrorRate();
    rate.judges_run = false;
    beside.measure = std::make_shared<const RunMeasure>(rate);
    beside.best_val_measure.reset();
    beside.best_measure_epoch = 0;
    beside.best_loss_epoch = 2;
    h = exported(beside, "beside");
    Check(h.best_by == "val_loss" && h.best_epoch == 2 && h.measure == "err" && h.val_measure_history.size() == 4,
          "the validation loss judged it: " + h.best_by + ", epoch " + std::to_string(h.best_epoch));
    // No measure, then no validation either.
    TrainingMetrics plain = run;
    plain.measure.reset();
    plain.best_loss_epoch = 2;
    h = exported(plain, "plain");
    Check(h.best_by == "val_loss" && h.best_epoch == 2 && h.measure.empty() && h.val_measure_history.empty() &&
              !h.best_val_measure,
          "a run without a measure: " + h.best_by + ", epoch " + std::to_string(h.best_epoch));
    plain.val_loss_history.clear();
    plain.best_loss_epoch = 0;
    h = exported(plain, "no_validation");
    Check(h.best_by == "loss" && h.best_epoch == 4,
          "a run without validation: " + h.best_by + ", epoch " + std::to_string(h.best_epoch));
    fs::remove_all(dir, ec);
}

// SI-SDR in dB of `sound` against `clean` over the first `own` samples, in
// float64, each less its mean first when `zero_mean`.
double SiSdr(const std::vector<float>& sound, const std::vector<float>& clean, size_t own, bool zero_mean) {
    double sound_mean = 0.0, clean_mean = 0.0;
    for (size_t i = 0; zero_mean && i < own; ++i) {
        sound_mean += sound[i] / static_cast<double>(own);
        clean_mean += clean[i] / static_cast<double>(own);
    }
    double dot = 0.0, power = 0.0;
    for (size_t i = 0; i < own; ++i) {
        dot += (sound[i] - sound_mean) * (clean[i] - clean_mean);
        power += (clean[i] - clean_mean) * (clean[i] - clean_mean);
    }
    double kept = 0.0, rest = 0.0;
    for (size_t i = 0; i < own; ++i) {
        const double part = dot / power * (clean[i] - clean_mean);
        kept += part * part;
        rest += (sound[i] - sound_mean - part) * (sound[i] - sound_mean - part);
    }
    return 10.0 * std::log10(kept / rest);
}

// The gain on batches: each clip over its own samples, every clip counting
// once, a silent clip and one nothing was added to left out; the same after its
// sums went through a checkpoint; and what the screens say of it.
void CheckSiSdrGain() {
    constexpr size_t kClips = 5, kLongest = 40;
    const std::vector<int32_t> own = {40, 25, 40, 40, 33};
    std::vector<std::vector<float>> clean(kClips), noisy(kClips), cleaned(kClips);
    std::vector<float> all_clean, all_noisy, all_cleaned;
    for (size_t c = 0; c < kClips; ++c) {
        for (size_t i = 0; i < kLongest; ++i) {
            const double t = static_cast<double>(i), scale = i < static_cast<size_t>(own[c]) ? 1.0 : 0.0;
            const double sound = c == 1 ? 0.0 : 0.1 + 0.5 * std::sin(0.3 * t + static_cast<double>(c));
            const double noise = c == 2 ? 0.0 : 0.05 + 0.2 * std::sin(2.1 * t * static_cast<double>(c + 1));
            clean[c].push_back(static_cast<float>(scale * sound));
            noisy[c].push_back(static_cast<float>(scale * (sound + noise)));
            cleaned[c].push_back(static_cast<float>(scale * (0.7 * sound + 0.1 * static_cast<double>(c + 1) * noise)));
        }
        all_clean.insert(all_clean.end(), clean[c].begin(), clean[c].end());
        all_noisy.insert(all_noisy.end(), noisy[c].begin(), noisy[c].end());
        all_cleaned.insert(all_cleaned.end(), cleaned[c].begin(), cleaned[c].end());
    }
    const std::vector<size_t> shape = {kClips, kLongest, 1};
    const Tensor lengths(std::vector<size_t>{kClips}, own.data(), DataType::Int32);
    Batch batch;
    batch.size = kClips;
    batch.fields.push_back({kSoundPart, Tensor(shape, all_noisy.data(), DataType::Float32), lengths});
    batch.fields.push_back({kCleanPart, Tensor(shape, all_clean.data(), DataType::Float32), lengths});
    const Tensor prediction(shape, all_cleaned.data(), DataType::Float32);

    TrainingConfiguration config;
    config.target.value_kind = TargetValueKind::Sound;
    const auto measure = RunMeasureOf(config);
    Check(measure && measure->key == "si_sdr_gain" && MeasuredInsteadOfAccuracy(measure),
          "a run whose targets are clean clips is judged by its SI-SDR gain, not by an accuracy");
    if (!measure) return;
    // A checkpoint keeps the key alone.
    for (const char* key : {kCIndexKey, kSiSdrGainKey, kEqualErrorRateKey, kMeanRecallKey}) {
        const auto by_key = RunMeasureByKey(key);
        Check(by_key && by_key->key == key, std::string("the measure of the key ") + key);
    }
    Check(!RunMeasureByKey("accuracy") && RunMeasureByKey(kSiSdrGainKey)->unit == "dB", "and none of another");
    for (const bool zero_mean : {false, true}) {
        config.loss_type = gui::NodeType::SISDRLoss;
        config.loss_params = {{"zero_mean", zero_mean ? "true" : "false"}};
        double before = 0.0, after = 0.0;
        for (const size_t c : {size_t{0}, size_t{3}, size_t{4}}) {
            before += SiSdr(noisy[c], clean[c], static_cast<size_t>(own[c]), zero_mean) / 3.0;
            after += SiSdr(cleaned[c], clean[c], static_cast<size_t>(own[c]), zero_mean) / 3.0;
        }
        SoundGain gain(config);
        gain.Add(prediction, batch);
        SoundGain resumed(config);
        resumed.Restore(gain.Read("test"));
        gain.Add(prediction, batch);
        resumed.Add(prediction, batch);
        const RunMeasureValue value = gain.Value("test"), again = resumed.Value("test");
        const std::string mean = zero_mean ? " (means taken off)" : "";
        Check(value.value && std::fabs(*value.value - (after - before)) < 1e-3 && value.Figure("before_db") &&
                  std::fabs(value.Figure("before_db")->value - before) < 1e-3 && value.Figure("after_db") &&
                  std::fabs(value.Figure("after_db")->value - after) < 1e-3,
              "the gain is the cleaned sound's SI-SDR less the noisy one's" + mean + ": " + value.text + ", by hand " +
                  std::to_string(after - before));
        Check(value.Count("clips") == 6 && value.Count("clips_left_out") == 4 && value.detail == "mean of 6 clips, 4 left out" &&
                  Contains(value.note, " 4 clips are not in it: silent, or with nothing added to take out."),
              "a silent clip and one nothing was added to are left out, and said: " + value.detail + " | " + value.note);
        Check(again.value && value.value && std::fabs(*again.value - *value.value) < 1e-5 && again.Count("clips") == 6 &&
                  again.Count("clips_left_out") == 4,
              "the sums a checkpoint holds go on to the same gain");
    }

    // The words of the approved screens.
    const auto kept = [&](double before_db, double after_db, uint64_t clips) {
        SoundGain::Totals totals{};
        for (MetricTotals& t : totals) t.weight_sum = static_cast<double>(clips);
        totals[0].loss_sum = before_db * static_cast<double>(clips);
        totals[1].loss_sum = after_db * static_cast<double>(clips);
        totals[0].total = clips;
        SoundGain gain(config);
        gain.Restore(totals);
        return gain.Value("test");
    };
    const RunMeasureValue train = kept(4.9, 14.4, 6000), val = kept(4.9, 13.2, 1200);
    Check(MeasureLogText(*measure, train) == "+9.5 dB" &&
              MeasureLogWords(*measure, &train, &val) == ", si_sdr_gain=+9.5 dB, val_si_sdr_gain=+8.3 dB",
          "the log: " + MeasureLogWords(*measure, &train, &val));
    TestingMetrics tested;
    tested.is_complete = true;
    tested.total_samples = 1200;
    tested.test_loss = -8.0f;
    tested.measure = measure;
    tested.test_measure = kept(4.9, 13.1, 1200);
    const test_report::View v = test_report::BuildView(tested, nullptr);
    const auto tile = [&](size_t i, const char* name, const char* value, const char* detail) {
        return i < v.measure_tiles.size() && v.measure_tiles[i].name == name && v.measure_tiles[i].value == value &&
               v.measure_tiles[i].detail == detail;
    };
    Check(v.measure_tiles.size() == 3 && tile(0, "SI-SDR gain", "+8.2 dB", "mean of 1200 clips") &&
              tile(1, "Before the model", "4.9 dB", "the noisy clips") &&
              tile(2, "After the model", "13.1 dB", "the cleaned clips"),
          "Run Test's tiles");
    Check(v.note == "The gain is how much closer to the clean clip the sound is after the model than before it. 0 dB means "
                    "the model did nothing useful." &&
              v.headline == "Test SI-SDR gain +8.2 dB",
          "Run Test's sentence: " + v.headline + " | " + v.note);
    const RunMeasureValue nothing = kept(0.0, 0.0, 0);
    Check(!nothing.value && MeasureTestWords(*measure, nothing) == "no clip with noise to take out" &&
              MeasureLogText(*measure, nothing) == "none",
          "a pass with nothing to take out has no gain, and says so");
    Check(td::MeasureCurveName(*measure, true) == "Validation" && td::MeasureCurveName(*measure, false) == "Train" &&
              measure->chart_title == "SI-SDR gain (dB)",
          "the Dashboard's chart and its two curves");
}

// Four rows, one-hot: rows 0 and 1 of B stand in each other's place, so each of
// them finds the other first and its own second; rows 2 and 3 find their own.
void CheckMeanRecall() {
    TrainingConfiguration config;
    config.target.value_kind = TargetValueKind::Pairs;
    const auto measure = RunMeasureOf(config);
    Check(measure && measure->key == kMeanRecallKey && measure->task == "matching_pairs" && measure->higher_is_better &&
              measure->judges_run && MeasuredInsteadOfAccuracy(measure) && !measure->has_train_value && !HasAccuracy(config),
          "a run that learns matching pairs is judged by its mean recall, has no accuracy, and no value on Train");
    if (!measure) return;
    std::vector<float> sides(4 * 2 * 4, 0.0f);  // [row, side, number]
    const size_t other[4] = {1, 0, 2, 3};
    for (size_t row = 0; row < 4; ++row) {
        sides[row * 8 + row] = 1.0f;
        sides[row * 8 + 4 + other[row]] = 1.0f;
    }
    PairRecallCollector pairs;
    pairs.Add(Tensor({4, 2, 4}, sides.data(), DataType::Float32), {0, 1, 2, 3});
    const RunMeasureValue value = pairs.Value({0, 1, 2, 3}, {"text", "audio"});
    // Each way 2 of 4 rows at 1, all at 5 and 10; luck gives 1 of 4 at 1.
    Check(value.value && std::fabs(*value.value - 2.5 / 3.0) < 1e-12 && value.text == "83.3 % (4 rows, chance 75.0 %)",
          "the mean of the six recalls, with its rows and what luck gives: " + value.text);
    Check(MeasureLogWords(*measure, nullptr, &value) + value.log_extra ==
              ", val_mean_recall=83.3 % (4 rows, chance 75.0 %)"
              ", text -> audio recall@1/5/10=50.0 % / 100.0 % / 100.0 %"
              ", audio -> text recall@1/5/10=50.0 % / 100.0 % / 100.0 %",
          "the log: " + MeasureLogWords(*measure, nullptr, &value) + value.log_extra);

    // Run Test and its files.
    TestingMetrics tested;
    tested.is_complete = true;
    tested.total_samples = 4;
    tested.test_loss = 1.25f;
    tested.measure = measure;
    tested.test_measure = value;
    const test_report::View v = test_report::BuildView(tested, nullptr);
    std::string tiles;
    for (const auto& tile : v.measure_tiles) tiles += tile.name + " " + tile.value + " (" + tile.detail + ") | ";
    Check(v.kind == "matching_pairs" && !v.classification && v.headline == "Test mean recall 83.3 %" &&
              tiles == "Rows 4 (searched among each other) | Different items 4 (of these rows) | "
                       "Chance 75.0 % (the mean recall of a guess) | ",
          "Run Test: " + v.headline + ": " + tiles);
    const auto row = [](const RunMeasureTable::Row& r) {
        std::string text = r.name + ":";
        for (const std::string& cell : r.cells) text += " " + cell;
        return text;
    };
    Check(v.measure_table && v.measure_table == value.table && v.measure_table->title == "Recall" &&
              v.measure_table->row_title == "Its own partner is among the" &&
              v.measure_table->columns == std::vector<std::string>{"first 1", "first 5", "first 10"} &&
              v.measure_table->rows.size() == 2 &&
              row(v.measure_table->rows[0]) == "text \xE2\x86\x92 audio: 50.0 % 100.0 % 100.0 %" &&
              row(v.measure_table->rows[1]) == "audio \xE2\x86\x92 text: 50.0 % 100.0 % 100.0 %" &&
              row(v.measure_table->chance) == "Chance: 25.0 % 100.0 % 100.0 %" && v.measure_table->warning.empty(),
          "the six recalls stand in a table with what a guess gives");
    Check(Contains(v.note, "Recall@10 of 4 rows is always 100 %."), "and that so few rows say little: " + v.note);
    const fs::path csv = fs::temp_directory_path() / "cyxwiz_mean_recall_test.csv";
    std::string error;
    Check(WriteTestResultsCsv(tested, csv.string(), &error), "the CSV is written " + error);
    const std::string written = Slurp(csv);
    std::error_code ignored;
    fs::remove(csv, ignored);
    Check(Contains(written, "Objective,matching_pairs\n") && Contains(written, "Mean recall,0.833333\n") &&
              Contains(written, "\"text -> audio, recall@1\",0.5\n") && Contains(written, "Chance,0.75\n") &&
              !Contains(written, "ccuracy"),
          "the CSV: " + written);

    // The Dashboard: Validation's card alone, and the header.
    const double none = std::numeric_limits<double>::quiet_NaN();
    td::RunFacts f = Facts(*measure, {none, none}, {0.4, *value.value});
    Edit(f).latest_val = value;
    Edit(f).best_epoch = 2;
    Edit(f).best = *value.value;
    Edit(f).best_table = value.table;
    Edit(f).learned = {{"scale", "Scale", "what it does", 1, {14.285f, 20.0f, 25.62f}},
                          {"bias", "Bias", "what it does", 2, {-10.0f, -9.95f, -9.894f}}};
    const auto cards = td::BuildCards(f);
    const td::Card* val = Find(cards, "##kpi_val_mean_recall");
    Check(val && val->label == "Validation mean recall" && val->value == "83.3 %" && val->direction == 1 &&
              Contains(val->tooltip, "83.3 % (4 rows, chance 75.0 %)") &&
              Contains(val->tooltip, "the highest validation mean recall"),
          "its card: " + (val ? val->label + " | " + val->value + " | " + val->tooltip : "none"));
    Check(!Find(cards, "##kpi_train_mean_recall") && !Find(cards, "##kpi_acc"), "no card of a Train value or an accuracy");
    const auto told = [](const td::Card* c) { return c ? c->label + " " + c->value + " | " + c->change + " | " + c->line2 : "none"; };
    const td::Card *scale = Find(cards, "##kpi_learned_scale"), *bias = Find(cards, "##kpi_learned_bias");
    Check(told(scale) == "Scale 25.6 | after epoch 2 | started at 14.3" && told(bias) == "Bias -9.89 | after epoch 2 | started at -10" &&
              val && scale > val && bias > scale,
          "while it trains, the last epoch's scale and bias after the recall: " + told(scale) + "; " + told(bias));

    // The table of the best epoch and of the last one, and the marks in the chart.
    td::MeasureTableView table = td::BuildMeasureTable(f, false);
    Check(table.title == "Recall of the Validation rows" && table.epochs == std::vector<std::string>{"Best epoch, 2", "Last epoch, 2"} &&
              table.epoch == 0 && table.table == value.table &&
              table.about == "4 rows, 4 different items. The mean of the six is the mean recall, 83.3 %: it picks the best epoch.",
          "the Dashboard's table: " + table.title + " | " + table.about);
    auto last = std::make_shared<RunMeasureTable>(*value.table);
    Edit(f).val.x.push_back(3.0);
    Edit(f).val.y.push_back(0.5);
    Edit(f).latest_val.table = last;
    table = td::BuildMeasureTable(f, true);
    Check(table.epoch == 1 && table.epochs.back() == "Last epoch, 3" && table.table == last, "the switch gives the last epoch's");
    Edit(f).best_table = nullptr;
    table = td::BuildMeasureTable(f, false);
    Check(table.epoch == 0 && table.epochs == std::vector<std::string>{"Last epoch, 3"} && table.table == last,
          "without a best epoch's table (an older checkpoint) the last one's stands alone");
    const td::MeasureMarks marks = td::BuildMeasureMarks(*f.measure);
    Check(marks.chance && std::fabs(*marks.chance - 75.0) < 1e-9 && marks.chance_text == "chance 75.0 %" && marks.best &&
              marks.best->x == 2.0 && std::fabs(marks.best->y - 250.0 / 3.0) < 1e-9 && marks.best_text == "best, epoch 2: 83.3 %",
          "the chart's marks: " + marks.chance_text + "; " + marks.best_text);
    // A resumed run before it validates again: only the best epoch's table is there.
    td::RunFacts resumed = f;
    Edit(resumed).latest_val = {};
    Edit(resumed).best_table = value.table;
    const td::MeasureMarks kept = td::BuildMeasureMarks(*resumed.measure);
    Check(kept.chance == marks.chance && kept.chance_text == marks.chance_text,
          "what a guess gives stays just after a resume: " + kept.chance_text);
    f.training = false;
    const auto ended = td::BuildCards(f);
    scale = Find(ended, "##kpi_learned_scale");
    Check(told(scale) == "Scale 25.6 | after epoch 2 | started at 14.3",
          "a run that ended with its last model shows that one's: " + told(scale));
    f.restored_epoch = 1;
    const auto earlier = td::BuildCards(f);
    Check(told(Find(earlier, "##kpi_learned_scale")) == "Scale 20.0 | at the best epoch | started at 14.3" &&
              Contains(Find(earlier, "##kpi_learned_scale")->tooltip, "After epoch 2: 25.6\nAt the best epoch, 1: 20.0"),
          "one that ended with its best model, that epoch's: " + told(Find(earlier, "##kpi_learned_scale")));
    const td::Series curve = td::ScaleCurve(*f.measure);
    Check(curve.x == std::vector<double>{0.0, 1.0, 2.0} && std::fabs(curve.y[0] - 14.285) < 1e-6, "the Scale chart starts before the first epoch");
    Edit(f).learned[0].history[1] = std::numeric_limits<float>::quiet_NaN();
    Check(td::ScaleCurve(*f.measure).x == std::vector<double>{0.0, 2.0} && td::ScaleCurve(td::RunFacts::Measure{}).Empty(),
          "an epoch without a value is left out, and a run without a scale has no curve");

    // How the run is going: by the recall, which picks the best epoch, and not by
    // the loss, which may rise meanwhile.
    const auto going = [&measure](const std::vector<double>& recalls, bool training) {
        td::RunFacts run = Facts(*measure, std::vector<double>(recalls.size(), std::numeric_limits<double>::quiet_NaN()), recalls);
        run.training = training;
        for (size_t i = 0; i < recalls.size(); ++i) {
            const double epoch = static_cast<double>(i + 1);
            run.train_loss_epochs.x.push_back(epoch);
            run.train_loss_epochs.y.push_back(2.0 - 0.3 * epoch);
            run.val_loss.x.push_back(epoch);
            run.val_loss.y.push_back(1.0 + 0.4 * epoch);
        }
        const td::Insights ins = td::BuildInsights(run);
        std::string said = ins.suggestion;
        for (const auto& r : ins.rows)
            if (r.label != "Training loss" && r.label != "Validation loss" && r.label != "Suggested")
                said += " | " + r.label + ": " + r.value;
        return said;
    };
    const std::string better = going({0.4, 0.5, 0.6, 0.7, 0.8}, false), worse = going({0.4, 0.8, 0.7, 0.5, 0.3}, true);
    Check(better == "Suggested: train longer | Validation mean recall: epoch 5: 80.0 % | Best validation: epoch 5: 80.0 %",
          "a recall that rises while the loss rises: " + better);
    Check(worse == "Suggested: consider stopping early | Validation mean recall: epoch 5: 30.0 % | "
                   "Best validation: epoch 2: 80.0 % | Falling: validation mean recall has fallen since epoch 3",
          "a recall that falls: " + worse);

    td::RunFacts done;
    done.last_executed_epoch = 6;
    done.total_epochs = 10;
    done.total_seconds = 60.0;
    td::HeaderFacts h;
    h.terminal_status = "early_stopped";
    h.terminal_reason = "validation_mean_recall_plateau_patience_3";
    h.has_test = true;
    h.classification = false;
    h.test_loss = 1.25;
    h.measure = measure;
    h.test_measure = value;
    const td::Header head = td::BuildHeader(done, h);
    Check(head.outcome == "Stopped early: the validation mean recall did not improve for 3 epochs." &&
              head.test == "Held-out test: Mean recall 83.3 % (4 rows, chance 75.0 %), loss 1.2500",
          "the header: " + head.outcome + " | " + head.test);
}

}  // namespace

int main() {
    try {
        if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
        CheckWords();
        CheckDashboard();
        CheckRunTest();
        CheckCheckpoint();
        CheckBestEpochSoFar();
        CheckExportedHistory();
        CheckSiSdrGain();
        CheckMeanRecall();
    } catch (const std::exception& e) {
        std::cout << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    if (g_failures == 0) std::cout << "test_run_measure: all checks passed" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
