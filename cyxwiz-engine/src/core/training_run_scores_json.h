#pragma once

#include "training_run_scores.h"
#include <nlohmann/json.hpp>

namespace cyxwiz {
inline void to_json(nlohmann::json& j, const RunScore& s) {
    j = {{"epoch", s.epoch}, {"loss", s.loss}};
    if (s.value) j["value"] = *s.value;
    if (s.rmse) j["rmse"] = *s.rmse;
    if (!s.detail.empty()) j["detail"] = s.detail;
    if (s.no_pairs) j["no_pairs"] = true;
    if (s.step >= 0) j["step"] = s.step;
    if (s.samples) j["samples"] = s.samples;
    if (s.sequence) j["sequence"] = s.sequence;
}

inline void from_json(const nlohmann::json& j, RunScore& s) {
    s = {};
    if (!j.is_object() || !j.contains("loss") || !j.at("loss").is_number()) return;
    s.epoch = j.value("epoch", 0);
    s.loss = j.at("loss").get<float>();
    if (j.contains("value") && j.at("value").is_number()) s.value = j.at("value").get<float>();
    if (j.contains("rmse") && j.at("rmse").is_number()) s.rmse = j.at("rmse").get<float>();
    s.detail = j.value("detail", "");
    s.no_pairs = j.value("no_pairs", false);
    s.step = j.value("step", int64_t{-1});
    s.samples = j.value("samples", uint64_t{0});
    s.sequence = j.value("sequence", uint64_t{0});
}

inline void to_json(nlohmann::json& j, const TrainingRunScores& m) {
    j = {{"metric", MetricKey(m.kind)}, {"batch_pending", m.batch_pending},
         {"validation_skipped", m.validation_skipped}};
    if (m.train.epoch) j["train"] = m.train;
    if (m.validation.epoch) j["validation"] = m.validation;
    if (m.best.epoch) j["best"] = m.best;
    if (m.restored.epoch) j["restored"] = m.restored;
    if (m.test.epoch) j["test"] = m.test;
    if (!m.best_path.empty()) j["best_path"] = m.best_path;
}

inline void from_json(const nlohmann::json& j, TrainingRunScores& m) {
    m.kind = ParseRunMetric(j.value("metric", ""));
    m.train = j.value("train", RunScore{});
    m.validation = j.value("validation", RunScore{});
    m.best = j.value("best", RunScore{});
    m.restored = j.value("restored", RunScore{});
    m.test = j.value("test", RunScore{});
    m.batch_pending = j.value("batch_pending", false);
    m.validation_skipped = j.value("validation_skipped", false);
    m.best_path = j.value("best_path", "");
}
} // namespace cyxwiz
