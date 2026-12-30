#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>

namespace cyxwiz {

// Only the executor knows which of the scalar accumulators was populated.
// Unknown is deliberate for older captures where zero could be a placeholder.
enum class RunMetric { Unknown, Accuracy, Regression, Concordance, TokenAccuracy };

inline const char* MetricKey(RunMetric kind) {
    switch (kind) {
        case RunMetric::Accuracy: return "accuracy";
        case RunMetric::Regression: return "mae";
        case RunMetric::Concordance: return "c_index";
        case RunMetric::TokenAccuracy: return "token_accuracy";
        default: return "unknown";
    }
}

inline RunMetric ParseRunMetric(std::string_view key) {
    for (auto k : {RunMetric::Accuracy, RunMetric::Regression, RunMetric::Concordance, RunMetric::TokenAccuracy})
        if (key == MetricKey(k)) return k;
    return RunMetric::Unknown;
}

inline const char* RunMetricName(RunMetric kind) {
    switch (kind) {
        case RunMetric::Accuracy: return "Accuracy";
        case RunMetric::Regression: return "MAE";
        case RunMetric::Concordance: return "C-index";
        case RunMetric::TokenAccuracy: return "Token accuracy";
        default: return "Metric";
    }
}

inline bool ScoreIsPercent(RunMetric kind) {
    return kind == RunMetric::Accuracy || kind == RunMetric::TokenAccuracy;
}

struct RunScore {
    int epoch = 0; // Zero means no observation in this scope.
    float loss = 0.f;
    std::optional<float> value;
    std::optional<float> rmse;
    std::string detail; // Existing concordance breakdown, when recorded.
    bool no_pairs = false;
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

inline RunScore ReportScore(RunMetric kind, int epoch, float loss, float accuracy, float mae,
                            float rmse, float concordance, const std::string& detail) {
    RunScore score;
    score.epoch = epoch;
    score.loss = loss;
    if (kind == RunMetric::Concordance) {
        if (std::isfinite(concordance) && concordance >= 0.f) score.value = concordance;
        else score.no_pairs = concordance < 0.f;
        score.detail = detail;
    } else if (kind == RunMetric::Regression) {
        if (std::isfinite(mae)) score.value = mae;
        if (std::isfinite(rmse)) score.rmse = rmse;
    } else if (ScoreIsPercent(kind) && std::isfinite(accuracy)) {
        score.value = accuracy;
    }
    return score;
}

inline std::string ScoreNumber(float v, bool percent = false) {
    char result[64];
    std::snprintf(result, sizeof result, percent ? "%.2f%%" : "%.4f", percent ? v * 100.0 : v);
    return result;
}

inline std::string ScoreText(RunMetric kind, const RunScore& score, bool pending = false) {
    if (kind == RunMetric::Unknown) return "Metric not recorded";
    std::string out = RunMetricName(kind);
    if (pending && !score.value) return out + " pending until epoch end";
    if (!score.value) return out + (score.no_pairs ? " unavailable (no comparable pairs)" : " not recorded");
    out += " " + ScoreNumber(*score.value, ScoreIsPercent(kind));
    if (score.rmse) out += "    RMSE " + ScoreNumber(*score.rmse);
    return out;
}

inline std::string CheckpointText(RunMetric kind, const RunScore& score) {
    if (kind == RunMetric::Unknown) return "Selection metric not recorded";
    if (kind == RunMetric::Concordance) return "Highest validation " + ScoreText(kind, score);
    return "Lowest validation loss " + ScoreNumber(score.loss);
}
} // namespace cyxwiz
