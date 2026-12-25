#include "run_measure.h"

#include "graph_compiler.h"
#include "sound_gain.h"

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

std::shared_ptr<const RunMeasure> RunMeasureOf(const TrainingConfiguration& config) {
    if (UsesTimeToEventTargets(config)) return std::make_shared<const RunMeasure>(CIndexMeasure());
    if (UsesSoundTargets(config)) return std::make_shared<const RunMeasure>(SiSdrGainMeasure());
    return nullptr;
}

bool BetterMeasure(const RunMeasure& measure, double a, double b) {
    return measure.higher_is_better ? a > b : a < b;
}

std::string MeasureText(const RunMeasure& measure, double value) {
    return Number(measure, value, measure.decimals, measure.sign);
}

std::string FineMeasureText(const RunMeasure& measure, double value) {
    return Number(measure, value, FineDecimals(measure), measure.sign);
}

std::string MeasureChangeText(const RunMeasure& measure, double change) {
    return Number(measure, std::abs(change), FineDecimals(measure), false);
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
