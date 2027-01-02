#include "run_measure.h"

#include "class_part_counts.h"
#include "graph_compiler.h"
#include "pair_recall_collector.h"
#include "sound_gain.h"

#include <cctype>
#include <cmath>
#include <cstdio>

namespace cyxwiz {

namespace {

std::string Number(const RunMeasure& measure, double value, int decimals, bool sign) {
    char text[64];
    std::snprintf(text, sizeof(text), sign ? "%+.*f" : "%.*f", decimals, value * measure.scale);
    return measure.unit.empty() ? std::string(text) : std::string(text) + " " + measure.unit;
}

int FineDecimals(const RunMeasure& measure) {
    return measure.fine_decimals >= 0 ? measure.fine_decimals : measure.decimals;
}

}  // namespace

const RunMeasureFigure* RunMeasureValue::Figure(std::string_view key) const {
    for (const RunMeasureFigure& figure : figures)
        if (figure.key == key) return &figure;
    return nullptr;
}

size_t RunMeasureValue::Count(std::string_view key) const {
    const RunMeasureFigure* figure = Figure(key);
    return figure && figure->value > 0.0 ? static_cast<size_t>(std::llround(figure->value)) : 0;
}

RunMeasure CIndexMeasure() {
    RunMeasure m;
    m.key = kCIndexKey;
    m.name = "C-index";
    m.task = "time_to_event";
    m.decimals = 3;
    m.fine_decimals = 4;
    m.val_what = "Harrell's C-index of the validation rows";
    m.val_about = "the share of comparable pairs of rows the model orders right (0.5 is chance, 1 a perfect ranking).";
    m.train_what = "Harrell's C-index of the training rows";
    m.train_about = "each row scored as its batch trained (as train accuracy is).";
    m.test_about = "Harrell's C-index: the share of comparable pairs of test rows the model orders right (0.5 is "
                   "chance, 1 a perfect ranking).";
    m.none_card = "no pairs";
    m.none_test = "no comparable pairs";
    m.none_header = "(no comparable pair)";
    m.none_log = "-1.0000";
    return m;
}

RunMeasure EqualErrorRateMeasure(const TrainingConfiguration& config) {
    const bool people = OverRecordings(config);
    const ClassWords words = ClassWordsFor(people);
    const std::string many = words.many, one = words.one;
    RunMeasure m;
    m.key = kEqualErrorRateKey;
    m.name = "Equal error rate";
    m.task = "verification";
    m.unit = "%";
    m.scale = 100.0;
    m.decimals = 1;
    m.higher_is_better = false;
    // A metric-learning loss has no class outputs: it reads any class.
    m.held_out_classes =
        config.dataset_roles.policy.whole_classes && config.metric_sampling == MetricSampling::None;
    m.instead_of_accuracy = m.held_out_classes;
    m.has_train_value = false;
    m.chart_title = "Equal error rate (%), lower is better";
    if (m.held_out_classes) m.val_curve = "Validation: " + many + " not in Train";
    const std::string what = "the rate at the threshold where the model mistakes two " + many +
                             " for one as often as it takes one " + one + " for two (0 % is perfect, 50 % is chance).";
    m.val_what = "The equal error rate over every pair of Validation " + std::string(words.items);
    m.val_about = what;
    m.test_about = "The equal error rate: " + what;
    m.none_card = "no pairs";
    m.none_test = "no pairs to compare";
    m.none_header = "(no pairs to compare)";
    m.none_log = "none";
    return m;
}

std::optional<RunMeasure> RunMeasureByKey(std::string_view key) {
    if (key == kCIndexKey) return CIndexMeasure();
    if (key == kSiSdrGainKey) return SiSdrGainMeasure();
    if (key == kEqualErrorRateKey) return EqualErrorRateMeasure(TrainingConfiguration{});
    if (key == kMeanRecallKey) return MeanRecallMeasure();
    return std::nullopt;
}

std::shared_ptr<const RunMeasure> RunMeasureOf(const TrainingConfiguration& config) {
    if (UsesTimeToEventTargets(config)) return std::make_shared<const RunMeasure>(CIndexMeasure());
    if (UsesSoundTargets(config)) return std::make_shared<const RunMeasure>(SiSdrGainMeasure());
    if (UsesPairTargets(config)) return std::make_shared<const RunMeasure>(MeanRecallMeasure());
    if (config.pair_metrics && config.pair_every_pair)
        return std::make_shared<const RunMeasure>(EqualErrorRateMeasure(config));
    return nullptr;
}

bool HasAccuracy(const TrainingConfiguration& config) {
    return !UsesContinuousTargetMetrics(config) && !TrainMeasuredOnly(RunMeasureOf(config));
}

std::string MeasureMidName(const RunMeasure& measure) {
    std::string name = measure.name;
    // A word, not letters that stand for one: its second letter is a small one.
    if (name.size() > 1 && std::islower(static_cast<unsigned char>(name[1])))
        name[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(name[0])));
    return name;
}

bool BetterMeasure(const RunMeasure& measure, double a, double b) {
    return measure.higher_is_better ? a > b : a < b;
}

bool BecomesBest(const RunMeasure& measure, const std::optional<double>& value, const std::optional<float>& best) {
    return value && std::isfinite(*value) && (!best || BetterMeasure(measure, static_cast<float>(*value), *best));
}

std::string MeasureText(const RunMeasure& measure, double value) {
    return Number(measure, value, measure.decimals, measure.sign);
}

std::string FineMeasureText(const RunMeasure& measure, double value) {
    return Number(measure, value, FineDecimals(measure), measure.sign);
}

std::string MeasureChangeText(const RunMeasure& measure, double change) {
    const std::string text = Number(measure, std::abs(change), FineDecimals(measure), false);
    // 95 % to 96 % is one point: "1 %" would read as a hundredth of it.
    return measure.unit == "%" ? text.substr(0, text.size() - 1) + "points" : text;
}

const std::string& MeasureWords(const RunMeasure& measure, const RunMeasureValue& value) {
    return value.text.empty() ? measure.none_log : value.text;
}

std::string MeasureLogText(const RunMeasure& measure, const RunMeasureValue& value) {
    if (!value.value) return measure.none_log;
    return measure.fine_decimals >= 0 || value.text.empty() ? FineMeasureText(measure, *value.value) : value.text;
}

std::string MeasureLogWords(const RunMeasure& measure, const RunMeasureValue* train, const RunMeasureValue* validation) {
    std::string words;
    if (train && !train->text.empty()) words += ", " + measure.key + "=" + train->text;
    if (validation && !validation->text.empty()) words += ", val_" + measure.key + "=" + validation->text;
    return words;
}

const std::string& MeasureTestWords(const RunMeasure& measure, const RunMeasureValue& value) {
    return value.text.empty() ? measure.none_test : value.text;
}

std::string MeasureHeaderWords(const RunMeasure& measure, const RunMeasureValue& value) {
    return measure.name + " " + (value.text.empty() ? measure.none_header : value.text);
}

}  // namespace cyxwiz
