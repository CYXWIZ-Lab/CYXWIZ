#include "training_run_scores.h"

#include "run_measure.h"

#include <cmath>
#include <cstdio>

namespace cyxwiz {

const RunMeasure* MeasureOfMetric(RunMetric kind) {
    if (!IsOwnMeasure(kind)) return nullptr;
    static const std::optional<RunMeasure> c_index = RunMeasureByKey(MetricKey(RunMetric::Concordance));
    static const std::optional<RunMeasure> gain = RunMeasureByKey(MetricKey(RunMetric::SiSdrGain));
    static const std::optional<RunMeasure> recall = RunMeasureByKey(MetricKey(RunMetric::MeanRecall));
    const auto& measure = kind == RunMetric::Concordance ? c_index : kind == RunMetric::SiSdrGain ? gain : recall;
    return measure ? &*measure : nullptr;
}

std::string RunMetricName(RunMetric kind) {
    if (const RunMeasure* measure = MeasureOfMetric(kind)) return measure->name;
    switch (kind) {
        case RunMetric::Accuracy: return "Accuracy";
        case RunMetric::Regression: return "MAE";
        case RunMetric::TokenAccuracy: return "Token accuracy";
        default: return "Metric";
    }
}

std::string RunMetricMidName(RunMetric kind) {
    const RunMeasure* measure = MeasureOfMetric(kind);
    return measure ? MeasureMidName(*measure) : RunMetricName(kind);
}

bool HasTrainScore(RunMetric kind) {
    const RunMeasure* measure = MeasureOfMetric(kind);
    return !measure || measure->has_train_value;
}

RunScore ReportScore(RunMetric kind, int epoch, float loss, float accuracy, float mae, float rmse,
                     const RunMeasureValue* measured) {
    RunScore score;
    score.epoch = epoch;
    score.loss = loss;
    if (IsOwnMeasure(kind)) {
        if (!measured) return score;
        if (measured->value && std::isfinite(*measured->value)) score.value = static_cast<float>(*measured->value);
        score.no_pairs = !measured->value;
        score.detail = measured->text;
    } else if (kind == RunMetric::Regression) {
        if (std::isfinite(mae)) score.value = mae;
        if (std::isfinite(rmse)) score.rmse = rmse;
    } else if (ScoreIsPercent(kind) && std::isfinite(accuracy)) {
        score.value = accuracy;
    }
    return score;
}

std::string ScoreNumber(float v, bool percent) {
    char result[64];
    std::snprintf(result, sizeof result, percent ? "%.2f%%" : "%.4f", percent ? v * 100.0 : v);
    return result;
}

std::string ScoreValueText(RunMetric kind, float value) {
    const RunMeasure* measure = MeasureOfMetric(kind);
    return measure ? FineMeasureText(*measure, value) : ScoreNumber(value, ScoreIsPercent(kind));
}

std::string NothingMeasuredText(RunMetric kind) {
    const RunMeasure* measure = MeasureOfMetric(kind);
    return measure ? measure->none_test : "no comparable pairs";
}

std::string ScoreText(RunMetric kind, const RunScore& score, bool pending) {
    if (kind == RunMetric::Unknown) return "Metric not recorded";
    // Training rows of a measure of a whole part have the loss alone.
    if (!score.value && !score.no_pairs && !HasTrainScore(kind)) return {};
    std::string out = RunMetricName(kind);
    if (pending && !score.value) return out + " pending until epoch end";
    if (!score.value) return out + (score.no_pairs ? " unavailable (" + NothingMeasuredText(kind) + ")" : " not recorded");
    out += " " + ScoreValueText(kind, *score.value);
    if (score.rmse) out += "    RMSE " + ScoreNumber(*score.rmse);
    return out;
}

std::string LossAndScoreText(RunMetric kind, const RunScore& score, bool pending) {
    const std::string result = ScoreText(kind, score, pending);
    return "Loss " + ScoreNumber(score.loss) + (result.empty() ? "" : "    " + result);
}

std::string CheckpointText(RunMetric kind, const RunScore& score) {
    if (kind == RunMetric::Unknown) return "Selection metric not recorded";
    const RunMeasure* measure = MeasureOfMetric(kind);
    if (!measure) return "Lowest validation loss " + ScoreNumber(score.loss);
    return (measure->higher_is_better ? "Highest validation " : "Lowest validation ") + MeasureMidName(*measure) + " " +
           (score.value ? FineMeasureText(*measure, *score.value)
                        : score.no_pairs ? "unavailable (" + NothingMeasuredText(kind) + ")" : "not recorded");
}

}  // namespace cyxwiz
