#pragma once

// A run's own measure beside its loss: a time-to-event run's C-index, a noise
// removal run's SI-SDR gain, a voice model's equal error rate. One mechanism
// for all of them: the epoch's log line, the Dashboard's cards and curves, the
// best checkpoint and early stopping, Run Test, the test export and the
// checkpoints read the measure from here, under its own key, name, unit and
// direction.
//
// A new measure is a RunMeasure (what it is), the branch of RunMeasureOf that
// says which runs have it, and its values where a pass is read
// (ReadPassMeasure, training_pass.h).

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

// What a run measures and the words for it.
struct RunMeasure {
    std::string key;   // the log's and the files': "c_index" (validation: "val_c_index")
    std::string name;  // the screen's: "C-index"
    std::string task;  // the kind of model, in a test's files: "time_to_event"
    // How a value is shown: value * scale with `decimals`, a plus before one
    // above 0 (`sign`), then the unit ("+9.5 dB", "9.4 %", "0.641").
    std::string unit;
    double scale = 1.0;
    int decimals = 3;
    bool sign = false;
    // >= 0: a value in the epoch's short log line and in a comparison of two
    // tests has these decimals; -1: it is shown there as everywhere.
    int fine_decimals = -1;
    bool higher_is_better = true;
    // The best epoch, the best checkpoint and early stopping follow the
    // validation part's value (else its loss).
    bool judges_run = true;
    // The run shows it instead of an accuracy (or MAE and RMSE); false: both.
    bool instead_of_accuracy = true;
    // The curves' chart, with the unit: "SI-SDR gain (dB)". Empty: they are
    // drawn with the run's other metrics (Custom Metrics).
    std::string chart_title;

    // The cards' hover: "<val_what> after epoch 3: <val_about>" and
    // "<train_what> in epoch 3, <train_about>".
    std::string val_what, val_about;
    std::string train_what, train_about;
    // Run Test's sentence about it.
    std::string test_about;
    // A pass with nothing to measure: on a card, in Run Test's headline, in
    // the Dashboard's test line and in the short log line.
    std::string none_card, none_test, none_header, none_log;
};

// One more figure of a pass: a noisy clip's own SI-SDR, a threshold, a count.
struct RunMeasureFigure {
    std::string key;     // the files': "before_db"
    double value = 0.0;
    // Shown as a tile of Run Test when it has a name: "Before the model",
    // "4.9 dB", "the noisy clips". Without one it is a count other parts read.
    std::string name;
    std::string text;
    std::string detail;
};

// A pass's value (Train, Validation or Test).
struct RunMeasureValue {
    std::optional<double> value;  // none: the pass had nothing to measure
    // The value in words: "+9.5 dB", "0.641 (A 0.652, B 0.630)".
    std::string text;
    std::string detail;     // Run Test's tile, its last line: "mean of 1200 clips"
    std::string qualifier;  // the validation card's name: "mean of 2 strata"
    std::string log_extra;  // the end of the epoch's log line: ", batches without an event=0 of 4"
    std::string note;       // why it is not what was asked for, when it is not
    std::vector<RunMeasureFigure> figures;

    const RunMeasureFigure* Figure(std::string_view key) const;
    // The figure as a count, 0 without it.
    size_t Count(std::string_view key) const;
};

inline constexpr const char* kCIndexKey = "c_index";

// Harrell's C-index of a time-to-event run (Cox Loss, TOFIX269 269.1). The
// figures of its passes: "batches" and "batches_without_event", and "strata"
// (the C-index is the mean over that many).
RunMeasure CIndexMeasure();

// The run's measure; null when it has none (its loss, with accuracy or MAE
// and RMSE). Shared: a run's live state is copied each batch and each frame.
std::shared_ptr<const RunMeasure> RunMeasureOf(const TrainingConfiguration& config);
// The run shows its measure and no accuracy, MAE or RMSE.
inline bool MeasuredInsteadOfAccuracy(const std::shared_ptr<const RunMeasure>& measure) {
    return measure && measure->instead_of_accuracy;
}

// `a` is the better value of the two.
bool BetterMeasure(const RunMeasure& measure, double a, double b);
// "+9.5 dB", "0.641"; the fine one: "0.6410" when the measure has more
// decimals there.
std::string MeasureText(const RunMeasure& measure, double value);
std::string FineMeasureText(const RunMeasure& measure, double value);
// A change between two values: "1.2 dB", "0.0210" (without its sign).
std::string MeasureChangeText(const RunMeasure& measure, double change);
// A pass's value in words, none_log when it has none.
const std::string& MeasureWords(const RunMeasure& measure, const RunMeasureValue& value);
// A pass's value in the epoch's short log line: the fine number for a measure
// that has one, else the value in words; none_log without a value.
std::string MeasureLogText(const RunMeasure& measure, const RunMeasureValue& value);
// ", c_index=0.641 (...), val_c_index=0.638 (...)" for a log line that shows
// the measure beside other figures. A part that is null, or that the measure
// has no words for, is left out.
std::string MeasureLogWords(const RunMeasure& measure, const RunMeasureValue* train, const RunMeasureValue* validation);
// A test's value in words, none_test when it has none.
const std::string& MeasureTestWords(const RunMeasure& measure, const RunMeasureValue& value);
// "SI-SDR gain +8.2 dB", "C-index 0.718 (A 0.733, B 0.703)", "C-index (no comparable pair)".
std::string MeasureHeaderWords(const RunMeasure& measure, const RunMeasureValue& value);

}  // namespace cyxwiz
