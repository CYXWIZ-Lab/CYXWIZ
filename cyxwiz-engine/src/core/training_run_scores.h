#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace cyxwiz {

struct RunMeasure;
struct RunMeasureValue;

// Only the executor knows which of the scalar accumulators was populated.
// Unknown is deliberate for older captures where zero could be a placeholder.
// Concordance, SiSdrGain and MeanRecall are a run's own measure (run_measure.h).
enum class RunMetric { Unknown, Accuracy, Regression, Concordance, TokenAccuracy, SiSdrGain, MeanRecall };

// A file's; for a run's own measure, that measure's key.
inline const char* MetricKey(RunMetric kind) {
    switch (kind) {
        case RunMetric::Accuracy: return "accuracy";
        case RunMetric::Regression: return "mae";
        case RunMetric::Concordance: return "c_index";
        case RunMetric::TokenAccuracy: return "token_accuracy";
        case RunMetric::SiSdrGain: return "si_sdr_gain";
        case RunMetric::MeanRecall: return "mean_recall";
        default: return "unknown";
    }
}

inline RunMetric ParseRunMetric(std::string_view key) {
    for (auto k : {RunMetric::Accuracy, RunMetric::Regression, RunMetric::Concordance, RunMetric::TokenAccuracy,
                   RunMetric::SiSdrGain, RunMetric::MeanRecall})
        if (key == MetricKey(k)) return k;
    return RunMetric::Unknown;
}

inline bool IsOwnMeasure(RunMetric kind) {
    return kind == RunMetric::Concordance || kind == RunMetric::SiSdrGain || kind == RunMetric::MeanRecall;
}
// Its words, unit and direction; null for the other kinds.
const RunMeasure* MeasureOfMetric(RunMetric kind);
// "Mean recall"; inside a sentence "mean recall".
std::string RunMetricName(RunMetric kind);
std::string RunMetricMidName(RunMetric kind);
// The Train rows have a score too; false: only their loss.
bool HasTrainScore(RunMetric kind);

inline bool ScoreIsPercent(RunMetric kind) {
    return kind == RunMetric::Accuracy || kind == RunMetric::TokenAccuracy;
}

struct RunScore {
    int epoch = 0; // Zero means no observation in this scope.
    float loss = 0.f;
    std::optional<float> value;
    std::optional<float> rmse;
    std::string detail; // The own measure's breakdown, when recorded.
    bool no_pairs = false; // The own measure had nothing to compare.
    int64_t step = -1;
    uint64_t samples = 0;
    uint64_t sequence = 0;
};

struct TrainingRunScores {
    RunMetric kind = RunMetric::Unknown;
    RunScore train, validation, best, restored, test;
    std::string best_path;
    bool batch_pending = false;
    bool validation_skipped = false;
};

// `measured`: the pass's value of the run's own measure; null when the pass has
// none (Train rows without one) or the kind is not one.
RunScore ReportScore(RunMetric kind, int epoch, float loss, float accuracy, float mae, float rmse,
                     const RunMeasureValue* measured);

std::string ScoreNumber(float v, bool percent = false);
// A value of the kind: "97.32%", "0.0410", "96.8 %".
std::string ScoreValueText(RunMetric kind, float value);
// Why a pass has no value: "no comparable pairs".
std::string NothingMeasuredText(RunMetric kind);
// "Mean recall 96.8 %"; empty for a training row that has the loss alone.
std::string ScoreText(RunMetric kind, const RunScore& score, bool pending = false);
// "Loss 0.3057    Mean recall 96.8 %".
std::string LossAndScoreText(RunMetric kind, const RunScore& score, bool pending = false);
// What chose the best epoch: "Highest validation mean recall 97.2 %".
std::string CheckpointText(RunMetric kind, const RunScore& score);
} // namespace cyxwiz
