#include "test_results_export.h"

#include "test_results_presentation.h"
#include "test_regression_rows.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace cyxwiz {

namespace {

std::string Objective(const TestingMetrics& m) {
    if (m.causal_lm_mode) return "causal_lm";
    if (m.regression_mode) return "regression";
    if (MeasuredInsteadOfAccuracy(m.measure)) return m.measure->task;
    return m.metric_learning_mode ? "metric_learning" : "classification";
}

// A CSV field: quoted when it holds a comma, quote or line break.
std::string Field(const std::string& text) {
    if (text.find_first_of(",\"\r\n") == std::string::npos) return text;
    std::string quoted = "\"";
    for (const char c : text) quoted += c == '"' ? std::string("\"\"") : std::string(1, c);
    return quoted + "\"";
}

bool Fail(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

bool WriteFile(const std::string& path, const std::string& content, std::string* error) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return Fail(error, "cannot open " + path + " for writing");
    file << content;
    file.close();
    if (!file) return Fail(error, "could not write " + path + " (is the disk full?)");
    return true;
}

// The shortest text that reads back as the same number.
template <typename T>
std::string Shortest(T value) {
    if (!std::isfinite(value)) return std::isnan(value) ? "nan" : value > 0 ? "inf" : "-inf";
    char buf[40];
    const auto end = std::to_chars(buf, buf + sizeof(buf), value);
    return std::string(buf, end.ptr);
}

// A risk as written: the model computes it in 32-bit, so its shortest float
// text ("0.29340887", not the double's "0.2934088706970215").
std::string RiskText(double risk) { return Shortest(static_cast<float>(risk)); }

// Why the measure is not what was asked for, and what its table leaves out.
std::string MeasureNote(const RunMeasureValue& value) {
    const std::string left_out = value.table ? value.table->warning : std::string();
    return value.note.empty() || left_out.empty() ? value.note + left_out : value.note + " " + left_out;
}

// The run's own measure (run_measure.h) as summary lines: "C-index,0.718",
// "C-index (text),...", its named figures and its note.
void WriteMeasureCsv(std::ostringstream& out, const TestingMetrics& m) {
    if (!m.measure) return;
    const std::string& name = m.measure->name;
    if (m.test_measure.value) out << Field(name) << "," << *m.test_measure.value << "\n";
    if (!m.test_measure.text.empty()) out << Field(name + " (text)") << "," << Field(m.test_measure.text) << "\n";
    for (const RunMeasureFigure& figure : m.test_measure.figures)
        if (!figure.name.empty()) out << Field(figure.name) << "," << figure.value << "\n";
    if (const std::string note = MeasureNote(m.test_measure); !note.empty())
        out << Field(name + " note") << "," << Field(note) << "\n";
}

// Pair Metrics over every pair: how many pairs of each kind scored in each
// step, as Results > Test draws them.
void WritePairScoresCsv(std::ostringstream& out, const TestingMetrics& m) {
    if (!m.pair_scores) return;
    const PairScores& scores = *m.pair_scores;
    const size_t steps = std::min(scores.same.size(), scores.other.size());
    if (steps == 0) return;
    const double width = (scores.to - scores.from) / static_cast<double>(steps);
    const char* by = scores.cosine ? "cosine" : "distance";
    out << "\nScores of the pairs\nFrom (" << by << "),To (" << by << "),Pairs of the same class,Pairs of two classes\n";
    for (size_t i = 0; i < steps; ++i)
        out << scores.from + static_cast<double>(i) * width << "," << scores.from + static_cast<double>(i + 1) * width
            << "," << scores.same[i] << "," << scores.other[i] << "\n";
}

// The same as JSON fields, under the measure's key: c_index, c_index_text,
// c_index_note and one c_index_<figure> per named figure.
void WriteMeasureJson(nlohmann::json& j, const TestingMetrics& m) {
    if (!m.measure) return;
    const std::string& key = m.measure->key;
    if (m.test_measure.value) j[key] = *m.test_measure.value;
    j[key + "_text"] = m.test_measure.text;
    for (const RunMeasureFigure& figure : m.test_measure.figures)
        if (!figure.name.empty()) j[key + "_" + figure.key] = figure.value;
    if (const std::string note = MeasureNote(m.test_measure); !note.empty()) j[key + "_note"] = note;
}

// The same for JSON, whose numbers are doubles: the double nearest that text.
double RiskNumber(double risk) {
    const std::string text = RiskText(risk);
    // strtod, not from_chars: Apple's libc++ only has floating from_chars from macOS 26.
    return std::strtod(text.c_str(), nullptr);
}

}  // namespace

bool WriteTestResultsCsv(const TestingMetrics& m, const std::string& path, std::string* error) {
    const auto regression = test_report::KeptRegressionRows(m);
    if (regression.problem) return Fail(error, regression.problem);
    std::ostringstream out;
    out << std::setprecision(6);
    out << "Test Results Summary\nMetric,Value\n";
    out << "Objective," << Objective(m) << "\n";
    out << "Quick test," << (m.partial ? "yes" : "no") << "\n";
    if (std::isfinite(m.test_loss)) out << "Loss," << m.test_loss << "\n";  // a table read as a test has none
    out << "Samples," << m.total_samples << "\n";
    if (!m.source_dataset.empty()) out << "Tested table," << Field(m.source_dataset) << "\n";
    WriteMeasureCsv(out, m);
    if (m.causal_lm_mode) {
        out << "Valid target tokens," << m.total_target_values << "\n";
        out << "Token accuracy," << m.test_accuracy << "\n";
    } else if (MeasuredInsteadOfAccuracy(m.measure)) {
        // The measure's lines: no accuracy, MAE or RMSE.
    } else if (m.regression_mode) {
        out << "Target values," << m.total_target_values << "\n";
        out << "MAE," << m.test_mae << "\n";
        out << "RMSE," << m.test_rmse << "\n";
    } else {
        out << "Accuracy," << m.test_accuracy << "\n";
        out << "Macro precision," << m.macro_precision << "\n";
        out << "Macro recall," << m.macro_recall << "\n";
        out << "Macro F1," << m.macro_f1 << "\n";
        out << "Weighted F1," << m.weighted_f1 << "\n";
        if (m.roc && m.roc->success) out << "AUC," << m.roc->auc << "\n";
        if (m.pr && m.pr->success) out << "Average precision," << m.pr->average_precision << "\n";
    }
    out << "Time (seconds)," << m.total_time_seconds << "\n";
    out << "Samples per second," << m.samples_per_second << "\n";
    WritePairScoresCsv(out, m);

    if (m.Classifies()) {
        out << "\nPer-class metrics\nClass,Precision,Recall,F1,Found (TP),False alarms (FP),Missed (FN),Support\n";
        for (size_t i = 0; i < m.per_class_metrics.size(); ++i) {
            const auto& c = m.per_class_metrics[i];
            out << Field(test_report::ClassName(m, static_cast<int>(i))) << "," << c.precision << "," << c.recall << ","
                << c.f1_score << "," << c.true_positives << "," << c.false_positives << "," << c.false_negatives << ","
                << c.support << "\n";
        }
        const auto& conf = m.confusion_matrix;
        out << "\nConfusion matrix (rows: actual, columns: predicted)\n";
        for (int j = 0; j < conf.num_classes; ++j) out << "," << Field(test_report::ClassName(m, j));
        out << "\n";
        for (int i = 0; i < conf.num_classes && static_cast<size_t>(i) < conf.matrix.size(); ++i) {
            out << Field(test_report::ClassName(m, i));
            for (const int64_t value : conf.matrix[static_cast<size_t>(i)]) out << "," << value;
            out << "\n";
        }
        const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
        if (samples > 0) {
            const bool by_dataset = m.row_ids.size() == samples;
            out << "\nPredictions\nIndex," << (by_dataset ? "Dataset row," : "") << "Predicted,Actual,Correct,Confidence\n";
            for (size_t i = 0; i < samples; ++i) {
                out << i << ",";
                if (by_dataset) out << DatasetRowNumber(m.row_ids[i]) << ",";
                out << Field(test_report::ClassName(m, m.predictions[i])) << ","
                    << Field(test_report::ClassName(m, m.ground_truth[i])) << ","
                    << (m.predictions[i] == m.ground_truth[i] ? "yes" : "no") << ","
                    << (i < m.confidences.size() ? m.confidences[i] : 0.0f) << "\n";
            }
        }
    }
    // A regression's kept rows: true and predicted per target.
    if (regression.count) {
        const size_t rows = regression.count, width = regression.width;
        const bool by_dataset = m.row_ids.size() == rows;
        out << "\nRows\nIndex" << (by_dataset ? ",Dataset row" : "");
        for (size_t k = 0; k < width; ++k) {
            const std::string n = width == 1 ? "" : " " + std::to_string(k + 1);
            out << ",True" << n << ",Predicted" << n << ",Error" << n;
        }
        const bool own_errors = m.row_errors.size() == rows;
        out << (own_errors ? ",Row error\n" : "\n");
        for (size_t i = 0; i < rows; ++i) {
            out << i;
            if (by_dataset) {
                out << ",";
                if (m.row_ids[i] >= 0) out << DatasetRowNumber(m.row_ids[i]);
            }
            for (size_t k = 0; k < width; ++k) {
                const float y = m.regression_truth[i * width + k], p = m.regression_predictions[i * width + k];
                out << ",";
                if (std::isfinite(y)) out << Shortest(y);
                out << ",";
                if (std::isfinite(p)) out << Shortest(p);
                out << ",";
                if (std::isfinite(y) && std::isfinite(p)) out << Shortest(static_cast<double>(p) - y);
            }
            if (own_errors) {
                out << ",";
                if (std::isfinite(m.row_errors[i])) out << Shortest(m.row_errors[i]);
            }
            out << "\n";
        }
    } else if (m.regression_mode && !m.row_errors.empty()) {
        // The values were not kept.
        const bool by_dataset = m.row_ids.size() == m.row_errors.size();
        out << "\nRows\nIndex" << (by_dataset ? ",Dataset row" : "") << ",Row error\n";
        for (size_t i = 0; i < m.row_errors.size(); ++i) {
            out << i;
            if (by_dataset) {
                out << ",";
                if (m.row_ids[i] >= 0) out << DatasetRowNumber(m.row_ids[i]);
            }
            out << ",";
            if (std::isfinite(m.row_errors[i])) out << Shortest(m.row_errors[i]);
            out << "\n";
        }
    }
    // A time-to-event model's rows: each row's risk.
    if (m.time_to_event_mode && !m.risks.empty()) {
        const bool by_dataset = m.row_ids.size() == m.risks.size();
        out << "\nRows\nIndex" << (by_dataset ? ",Dataset row" : "") << ",Risk\n";
        for (size_t i = 0; i < m.risks.size(); ++i) {
            out << i;
            if (by_dataset) out << "," << DatasetRowNumber(m.row_ids[i]);
            out << "," << RiskText(m.risks[i]) << "\n";
        }
    }
    return WriteFile(path, out.str(), error);
}

bool WriteTestResultsJson(const TestingMetrics& m, const std::string& path, std::string* error) {
    const auto regression = test_report::KeptRegressionRows(m);
    if (regression.problem) return Fail(error, regression.problem);
    nlohmann::json j;
    j["objective"] = Objective(m);
    j["quick_test"] = m.partial;
    if (m.partial) {
        j["batch_limit"] = m.batch_limit;
        j["total_batches"] = m.total_batches;
    }
    if (std::isfinite(m.test_loss)) j["loss"] = m.test_loss;
    j["total_samples"] = m.total_samples;
    j["time_seconds"] = m.total_time_seconds;
    j["samples_per_second"] = m.samples_per_second;
    if (!m.source_dataset.empty()) j["tested_table"] = m.source_dataset;
    WriteMeasureJson(j, m);
    if (m.pair_scores) j["pair_scores"] = nlohmann::json::parse(PairScoresToJson(*m.pair_scores));
    if (m.causal_lm_mode) {
        j["valid_target_tokens"] = m.total_target_values;
        j["token_accuracy"] = m.test_accuracy;
        if (m.preference_mode) {
            j["preference_pairs"] = m.preference_pairs;
            j["margin"] = m.test_margin;
            j["reward_accuracy"] = m.test_reward_accuracy;
        }
    } else if (m.time_to_event_mode) {
        nlohmann::json out_rows = nlohmann::json::array();
        for (size_t i = 0; i < m.risks.size(); ++i) {
            nlohmann::json row = {{"risk", RiskNumber(m.risks[i])}};
            if (m.row_ids.size() == m.risks.size()) row["dataset_row"] = DatasetRowNumber(m.row_ids[i]);
            out_rows.push_back(std::move(row));
        }
        j["rows"] = out_rows;
    } else if (m.regression_mode) {
        j["total_target_values"] = m.total_target_values;
        j["mae"] = m.test_mae;
        j["rmse"] = m.test_rmse;
        if (regression.count) {
            const size_t rows = regression.count, width = regression.width;
            nlohmann::json::array_t out_rows;
            out_rows.reserve(rows);
            for (size_t i = 0; i < rows; ++i) {
                auto& row = out_rows.emplace_back();
                nlohmann::json::array_t truth, predicted;
                truth.reserve(width);
                predicted.reserve(width);
                for (size_t k = 0; k < width; ++k) {
                    truth.emplace_back(m.regression_truth[i * width + k]);
                    predicted.emplace_back(m.regression_predictions[i * width + k]);
                }
                row["true"] = std::move(truth);
                row["predicted"] = std::move(predicted);
                if (m.row_errors.size() == rows) row["row_error"] = m.row_errors[i];
                if (m.row_ids.size() == rows && m.row_ids[i] >= 0) row["dataset_row"] = DatasetRowNumber(m.row_ids[i]);
            }
            j["rows"] = std::move(out_rows);
        } else if (!m.row_errors.empty()) {
            nlohmann::json::array_t out_rows;
            out_rows.reserve(m.row_errors.size());
            for (size_t i = 0; i < m.row_errors.size(); ++i) {
                auto& row = out_rows.emplace_back();
                row["row_error"] = m.row_errors[i];
                if (m.row_ids.size() == m.row_errors.size() && m.row_ids[i] >= 0) row["dataset_row"] = DatasetRowNumber(m.row_ids[i]);
            }
            j["rows"] = std::move(out_rows);
        }
    } else if (m.Classifies()) {
        j["accuracy"] = m.test_accuracy;
        j["macro_precision"] = m.macro_precision;
        j["macro_recall"] = m.macro_recall;
        j["macro_f1"] = m.macro_f1;
        j["weighted_f1"] = m.weighted_f1;
    }
    if (m.pair_metrics) {
        const auto& p = *m.pair_metrics;
        j["pair_metrics"] = {{"accuracy", p.accuracy},
                             {"threshold", p.threshold},
                             {"pair_count", p.pair_count},
                             {"positive_distance_mean", p.positive_distance_mean},
                             {"negative_distance_mean", p.negative_distance_mean}};
    }
    if (m.retrieval_metrics) {
        const auto& r = *m.retrieval_metrics;
        j["retrieval_metrics"] = {{"k", r.k}, {"recall_at_k", r.recall_at_k}, {"mean_reciprocal_rank", r.mean_reciprocal_rank}};
    }
    if (m.Classifies()) {
        nlohmann::json classes = nlohmann::json::array();
        for (size_t i = 0; i < m.per_class_metrics.size(); ++i) {
            const auto& c = m.per_class_metrics[i];
            classes.push_back({{"class_id", c.class_id},
                               {"class_name", test_report::ClassName(m, static_cast<int>(i))},
                               {"precision", c.precision},
                               {"recall", c.recall},
                               {"f1_score", c.f1_score},
                               {"support", c.support},
                               {"true_positives", c.true_positives},
                               {"false_positives", c.false_positives},
                               {"false_negatives", c.false_negatives}});
        }
        j["per_class_metrics"] = classes;
        nlohmann::json names = nlohmann::json::array();
        for (int i = 0; i < m.confusion_matrix.num_classes; ++i) names.push_back(test_report::ClassName(m, i));
        j["confusion_matrix"] = {{"class_names", names}, {"matrix", m.confusion_matrix.matrix}};
        const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
        nlohmann::json predictions = nlohmann::json::array();
        for (size_t i = 0; i < samples; ++i)
        {
            nlohmann::json p = {{"predicted", m.predictions[i]},
                                {"actual", m.ground_truth[i]},
                                {"confidence", i < m.confidences.size() ? m.confidences[i] : 0.0f}};
            if (m.row_ids.size() == samples) p["dataset_row"] = DatasetRowNumber(m.row_ids[i]);
            predictions.push_back(std::move(p));
        }
        j["predictions"] = predictions;
        if (m.roc && m.roc->success)
            j["roc"] = {{"auc", m.roc->auc},
                        {"fpr", m.roc->fpr},
                        {"tpr", m.roc->tpr},
                        {"class_auc", m.roc->class_auc},
                        {"class_fpr", m.roc->class_fpr},
                        {"class_tpr", m.roc->class_tpr}};
        if (m.pr && m.pr->success)
            j["precision_recall"] = {{"average_precision", m.pr->average_precision},
                                     {"recall", m.pr->recall},
                                     {"precision", m.pr->precision},
                                     {"class_ap", m.pr->class_ap},
                                     {"class_recall", m.pr->class_recall},
                                     {"class_precision", m.pr->class_precision}};
        if (!m.curves_note.empty()) j["curves_note"] = m.curves_note;
    }
    return WriteFile(path, j.dump(2) + "\n", error);
}

// ---- Per-row predictions with an ID ------------------------------------------

namespace {

// A class as the export writes it: its name, or its number when it has none
// (never "Class 3": a reader of the file wants the label value).
std::string ClassLabel(const TestingMetrics& m, int index) {
    const std::string name = test_report::ClassName(m, index);
    return name == "Class " + std::to_string(index) ? std::to_string(index) : name;
}

}  // namespace

std::vector<RowPrediction> RowPredictionChoices(const TestingMetrics& m) {
    if (m.causal_lm_mode || m.metric_learning_mode) return {};
    if (m.time_to_event_mode || m.regression_mode) return {RowPrediction::Value};
    if (!m.Classifies()) return {};  // its measure
    return {RowPrediction::Class, RowPrediction::Probability};
}

const char* RowPredictionLabel(const TestingMetrics& m, RowPrediction kind) {
    switch (kind) {
        case RowPrediction::Value: return m.time_to_event_mode ? "Risk" : "Value";
        case RowPrediction::Class: return "Class";
        case RowPrediction::Probability: return "Probability";
    }
    return "";
}

size_t RowPredictionRows(const TestingMetrics& m, RowPrediction kind) {
    switch (kind) {
        case RowPrediction::Value:
            if (m.time_to_event_mode) return m.risks.size();
            return test_report::KeptRegressionRows(m).count;
        case RowPrediction::Class: return m.Classifies() ? m.predictions.size() : 0;
        case RowPrediction::Probability:
            return m.Classifies() && m.probability_classes > 0
                       ? m.class_probabilities.size() / static_cast<size_t>(m.probability_classes)
                       : 0;
    }
    return 0;
}

std::string RowPredictionsProblem(const TestingMetrics& m, RowPrediction kind) {
    const auto choices = RowPredictionChoices(m);
    if (std::find(choices.begin(), choices.end(), kind) == choices.end())
        return choices.empty()
                   ? "this model gives no one prediction per row"
                   : std::string("a ") + (m.time_to_event_mode ? "time-to-event model" : m.regression_mode ? "regression" : "classifier") +
                         " has no " + RowPredictionLabel(m, kind) + " prediction";
    // A graph that reads several inputs keeps no per-row results, but a
    // time-to-event model's risks and rows come from its C-index pass.
    if (!m.rows_note.empty() && !m.time_to_event_mode) return m.rows_note;
    if (m.regression_mode && !m.time_to_event_mode) {
        if (const auto regression = test_report::KeptRegressionRows(m); regression.problem) return regression.problem;
    }
    const size_t rows = RowPredictionRows(m, kind);
    if (rows == 0) {
        if (kind == RowPrediction::Probability)
            return m.curves_note.empty() ? std::string("the class probabilities were not kept") : m.curves_note;
        if (m.regression_mode && !m.regression_note.empty()) return m.regression_note;
        return "the test kept no per-row predictions; test again";
    }
    if (m.row_ids.size() != rows)
        return "the test does not know each prediction's table row (its batches did not report them), so no ID can be added";
    return {};
}

std::string DefaultRowIdColumn(const std::vector<std::string>& columns, const std::map<std::string, ColumnRole>& user_roles,
                               const std::string& table, const std::map<std::string, std::string>& picked) {
    if (const auto pick = picked.find(table);
        pick != picked.end() &&
        (pick->second.empty() || std::find(columns.begin(), columns.end(), pick->second) != columns.end()))
        return pick->second;
    for (const auto& c : columns)
        if (const auto role = user_roles.find(c); role != user_roles.end() && role->second == ColumnRole::Id) return c;
    for (const auto& c : columns)
        if (IdColumnName(c)) return c;
    return {};
}

// Validate values while writing the requested rows. A live preview must not
// scan millions of predictions every frame. A full export checks every row
// before opening the destination.
static std::string FormatRowPredictions(const TestingMetrics& m, RowPrediction kind, const std::string& id_column,
                                        const std::vector<std::string>& ids, size_t shown, std::string* error) {
    std::string out = Field(id_column.empty() ? std::string("id") : id_column);
    const size_t width = kind == RowPrediction::Value && m.regression_mode && !m.time_to_event_mode
                             ? static_cast<size_t>(m.regression_width) : 1;
    const size_t classes = static_cast<size_t>(std::max(m.probability_classes, 0));
    if (kind == RowPrediction::Probability && classes > 2) {
        for (size_t k = 0; k < classes; ++k) out += "," + Field(ClassLabel(m, static_cast<int>(k)));
    } else if (width > 1) {
        for (size_t k = 0; k < width; ++k) out += ",prediction_" + std::to_string(k + 1);
    } else {
        out += ",prediction";
    }
    out += "\n";
    for (size_t i = 0; i < shown; ++i) {
        out += Field(ids[i]);
        switch (kind) {
            case RowPrediction::Value:
                if (m.time_to_event_mode) out += "," + RiskText(m.risks[i]);
                else {
                    for (size_t k = 0; k < width; ++k) {
                        const float prediction = m.regression_predictions[i * width + k];
                        if (!std::isfinite(prediction)) {
                            Fail(error, "regression prediction at test row " + std::to_string(i + 1) +
                                        ", target " + std::to_string(k + 1) +
                                        " is not finite. Check the model output and run the test again.");
                            return {};
                        }
                        out += "," + Shortest(prediction);
                    }
                }
                break;
            case RowPrediction::Class: out += "," + Field(ClassLabel(m, m.predictions[i])); break;
            case RowPrediction::Probability:
                if (classes == 2) out += "," + Shortest(m.class_probabilities[i * 2 + 1]);
                else
                    for (size_t k = 0; k < classes; ++k) out += "," + Shortest(m.class_probabilities[i * classes + k]);
                break;
        }
        out += "\n";
    }
    return out;
}

std::string RowPredictionsCsv(const TestingMetrics& m, RowPrediction kind, const std::string& id_column,
                              const std::vector<std::string>& ids, size_t max_rows) {
    if (!RowPredictionsProblem(m, kind).empty()) return {};
    const size_t rows = RowPredictionRows(m, kind);
    const size_t shown = max_rows == 0 ? rows : std::min(rows, max_rows);
    // Every row's ID, or (a preview) at least the shown rows'.
    if (max_rows == 0 ? ids.size() != rows : ids.size() < shown) return {};
    return FormatRowPredictions(m, kind, id_column, ids, shown, nullptr);
}

size_t MissingRowIds(const std::vector<std::string>& ids) {
    return static_cast<size_t>(std::count_if(ids.begin(), ids.end(), [](const std::string& id) { return id.empty(); }));
}

std::string MissingRowIdsProblem(const std::vector<std::string>& ids, const std::string& id_column) {
    return MissingRowIdsText(MissingRowIds(ids), id_column);
}

std::string MissingRowIdsText(size_t missing, const std::string& id_column) {
    if (missing == 0) return {};
    return std::to_string(missing) + (missing == 1 ? " test row has" : " test rows have") + " no value in '" + id_column +
           "': a line with no ID cannot be matched to its row. Fill the column, or pick another ID column or the "
           "dataset row";
}

bool WriteRowPredictionsCsv(const TestingMetrics& m, RowPrediction kind, const std::string& id_column,
                            const std::vector<std::string>& ids, const std::string& path, std::string* error) {
    if (std::string problem = RowPredictionsProblem(m, kind); !problem.empty()) return Fail(error, problem);
    if (ids.size() != RowPredictionRows(m, kind))
        return Fail(error, "the ID column gave " + std::to_string(ids.size()) + " values for " +
                               std::to_string(RowPredictionRows(m, kind)) + " test rows");
    if (std::string problem = MissingRowIdsProblem(ids, id_column); !problem.empty()) return Fail(error, problem);
    const auto csv = FormatRowPredictions(m, kind, id_column, ids, ids.size(), error);
    return !csv.empty() && WriteFile(path, csv, error);
}

}  // namespace cyxwiz
