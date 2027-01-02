#include "test_predictions_metrics.h"

#include "arrow_number.h"
#include "test_predictions_table.h"

#include <arrow/api.h>
#include <arrow/type_traits.h>
#include <arrow/util/key_value_metadata.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string_view>

namespace cyxwiz {

std::shared_ptr<arrow::Table> PredictionsTableFromMetrics(const TestingMetrics& m, uint64_t model_serial) {
    if (m.causal_lm_mode) return nullptr;
    // A regression kept by its errors alone takes its mean error along.
    const bool errors_only = m.regression_mode && m.regression_truth.empty();
    const test_predictions_detail::SourceView source{
        m.row_ids, m.source_dataset, m.test_loss, m.total_time_seconds, m.partial, m.row_files, model_serial,
        errors_only ? std::optional<double>(m.test_mae) : std::nullopt};
    if (m.regression_mode)
        return source.Regression(m.regression_truth, m.regression_predictions, m.regression_width, m.row_errors);
    if (m.ground_truth.empty() || m.predictions.size() != m.ground_truth.size() ||
        m.confidences.size() != m.ground_truth.size()) return nullptr;
    std::vector<std::string> class_names;
    class_names.reserve(m.per_class_metrics.size());
    for (const auto& c : m.per_class_metrics) class_names.push_back(c.class_name);
    return source.Classifier(m.ground_truth, m.predictions, m.confidences, m.class_probabilities,
                             m.probability_classes, class_names);
}

namespace {

std::string MetadataValue(const arrow::Table& table, const char* key) {
    const auto metadata = table.schema()->metadata();
    if (!metadata) return {};
    const int at = metadata->FindKey(key);
    return at >= 0 ? metadata->value(at) : std::string();
}

std::vector<std::string> SplitLines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t end = text.find('\n', start);
        lines.push_back(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return lines;
}

// Columns can have different chunk boundaries. A cursor per column keeps
// row-major accumulation in double without materializing two double matrices.
struct NumericColumn {
    std::shared_ptr<arrow::ChunkedArray> values;
    size_t chunk = 0;
    int64_t offset = 0;

    bool ValidFor(const arrow::Table& table) const {
        return values && values->length() == table.num_rows() && IsArrowNumber(values->type()->id());
    }

    // Consume exactly one value per table row after validating the column length.
    double Next() {
        const auto& chunks = values->chunks();
        while (offset == chunks[chunk]->length()) {
            ++chunk;
            offset = 0;
        }
        return ArrowNumberAt(*chunks[chunk], offset++);
    }
};

bool ReadClassifier(const arrow::Table& table, TestingMetrics& m, std::string& error) {
    const size_t rows = static_cast<size_t>(table.num_rows());
    std::vector<int64_t> truth, predicted;
    if (!ReadPredictionIntegers(table, "true_class", truth) || !ReadPredictionIntegers(table, "predicted_class", predicted)) {
        error = "the true_class / predicted_class columns are missing or not whole numbers";
        return false;
    }
    NumericColumn confidence{table.GetColumnByName("confidence")};
    const bool have_confidence = confidence.ValidFor(table);

    // The saved format stores scores in class order. Read by field position
    // so even older files with duplicate score names retain all their scores.
    NumericColumn positive{table.GetColumnByName("score")};
    const bool binary = positive.ValidFor(table);
    std::vector<NumericColumn> scores;
    if (!positive.values) {
        for (int i = 0; i < table.num_columns(); ++i) {
            if (table.field(i)->name().rfind("score_", 0) != 0) continue;
            scores.push_back({table.column(i)});
            if (!scores.back().ValidFor(table)) {
                scores.clear();
                break;
            }
        }
    }
    const size_t score_count = binary ? 2 : scores.size();

    std::vector<std::string> names;
    const auto metadata = table.schema()->metadata();
    const int exact = metadata ? metadata->FindKey(kTestPredictionsClassNamesJsonKey) : -1;
    if (exact >= 0) {
        const auto labels = nlohmann::json::parse(metadata->value(exact), nullptr, false);
        if (!labels.is_array() || !std::all_of(labels.begin(), labels.end(), [](const auto& v) { return v.is_string(); })) {
            error = "class_names_json must be an array of class names";
            return false;
        }
        names = labels.get<std::vector<std::string>>();
    } else {
        const auto joined = MetadataValue(table, kTestPredictionsClassNamesKey);
        if (!joined.empty()) names = SplitLines(joined);
    }
    int64_t highest = -1;
    for (size_t i = 0; i < rows; ++i) {
        if (truth[i] < 0 || predicted[i] < 0) {
            error = "a class index is negative";
            return false;
        }
        highest = std::max({highest, truth[i], predicted[i]});
        if (highest >= (std::numeric_limits<int>::max)()) {
            error = "a class index exceeds the supported class count";
            return false;
        }
    }
    const int classes = static_cast<int>(std::max<int64_t>({highest + 1, static_cast<int64_t>(names.size()),
                                                            static_cast<int64_t>(score_count)}));

    m.confusion_matrix.Resize(classes);
    m.confusion_matrix.class_names = names;
    m.per_class_metrics.assign(static_cast<size_t>(classes), ClassMetrics{});
    for (int c = 0; c < classes; ++c)
        m.per_class_metrics[static_cast<size_t>(c)].class_name =
            static_cast<size_t>(c) < names.size() && !names[static_cast<size_t>(c)].empty() ? names[static_cast<size_t>(c)]
                                                                                            : "Class " + std::to_string(c);
    m.ground_truth.reserve(rows);
    m.predictions.reserve(rows);
    m.confidences.reserve(rows);
    for (size_t i = 0; i < rows; ++i) {
        const int t = static_cast<int>(truth[i]);
        const int p = static_cast<int>(predicted[i]);
        m.ground_truth.push_back(t);
        m.predictions.push_back(p);
        m.confidences.push_back(have_confidence ? static_cast<float>(confidence.Next()) : 1.0f);
        m.confusion_matrix.Add(t, p);
        if (t == p) ++m.correct_predictions;
    }
    if (score_count >= 2 && score_count == static_cast<size_t>(classes)) {
        m.probability_classes = classes;
        m.class_probabilities.reserve(rows * score_count);
        for (size_t i = 0; i < rows; ++i) {
            if (binary) {
                const double p = positive.Next();
                m.class_probabilities.push_back(static_cast<float>(1.0 - p));
                m.class_probabilities.push_back(static_cast<float>(p));
            } else {
                for (auto& column : scores) m.class_probabilities.push_back(static_cast<float>(column.Next()));
            }
        }
    }
    FinishClassifierMetrics(m);
    return true;
}

struct RegressionErrors {
    double absolute = 0.0, squared = 0.0;
    size_t counted = 0;

    void Add(double actual, double estimate) {
        const double e = estimate - actual;
        if (std::isnan(e)) return;
        absolute += std::abs(e);
        squared += e * e;
        ++counted;
    }

    void Finish(TestingMetrics& m, int width) const {
        m.regression_mode = true;
        m.regression_width = width;
        m.total_target_values = m.regression_truth.size();
        m.test_mae = counted ? static_cast<float>(absolute / static_cast<double>(counted)) : 0.0f;
        m.test_rmse = counted ? static_cast<float>(std::sqrt(squared / static_cast<double>(counted))) : 0.0f;
    }
};

bool ReadRegression(const arrow::Table& table, TestingMetrics& m, std::string& error) {
    const size_t rows = static_cast<size_t>(table.num_rows());
    std::vector<std::pair<std::string, std::string>> targets;  // true, predicted
    if (table.GetColumnByName("true_value")) {
        targets.emplace_back("true_value", "predicted_value");
    } else {
        for (int t = 0; table.GetColumnByName("true_" + std::to_string(t)); ++t)
            targets.emplace_back("true_" + std::to_string(t), "predicted_" + std::to_string(t));
    }
    if (NumericColumn row_error{table.GetColumnByName("row_error")}; row_error.ValidFor(table)) {
        m.row_errors.reserve(rows);
        double squared = 0.0;
        for (size_t i = 0; i < rows; ++i) {
            const double e = row_error.Next();
            m.row_errors.push_back(static_cast<float>(e));
            squared += e * e;
        }
        if (targets.empty()) {
            m.regression_mode = true;
            m.test_rmse = static_cast<float>(std::sqrt(squared / static_cast<double>(rows)));
            const std::string mae = MetadataValue(table, kTestPredictionsMaeKey);
            m.test_mae = mae.empty() ? NAN : std::strtof(mae.c_str(), nullptr);
            return true;
        }
    }
    if (targets.empty()) {
        error = "the table has neither class columns (true_class) nor target columns (true_value)";
        return false;
    }
    const size_t width = targets.size();
    std::vector<NumericColumn> truth(width), predicted(width);
    for (size_t t = 0; t < width; ++t) {
        truth[t].values = table.GetColumnByName(targets[t].first);
        predicted[t].values = table.GetColumnByName(targets[t].second);
        if (!truth[t].ValidFor(table) || !predicted[t].ValidFor(table)) {
            error = "'" + targets[t].first + "' / '" + targets[t].second + "' are missing or not numbers";
            return false;
        }
    }
    m.regression_truth.reserve(rows * width);
    m.regression_predictions.reserve(rows * width);
    RegressionErrors errors;
    for (size_t i = 0; i < rows; ++i) {
        for (size_t t = 0; t < width; ++t) {
            const double actual = truth[t].Next();
            const double estimate = predicted[t].Next();
            m.regression_truth.push_back(static_cast<float>(actual));
            m.regression_predictions.push_back(static_cast<float>(estimate));
            errors.Add(actual, estimate);
        }
    }
    if (!errors.counted) {
        error = "no row has both a true and a predicted value";
        return false;
    }
    errors.Finish(m, static_cast<int>(width));
    return true;
}

}  // namespace

bool MetricsFromPredictionsTable(const arrow::Table& table, TestingMetrics& out, std::string& error) {
    out = TestingMetrics{};
    if (table.num_rows() == 0) {
        error = "the table has no rows";
        return false;
    }
    const bool classifier = table.GetColumnByName("true_class") != nullptr;
    if (!(classifier ? ReadClassifier(table, out, error) : ReadRegression(table, out, error))) return false;

    out.total_samples = static_cast<int64_t>(table.num_rows());
    out.source_dataset = MetadataValue(table, kTestPredictionsSourceKey);
    if (table.GetColumnByName("row_id") &&
        (!ReadPredictionIntegers(table, "row_id", out.row_ids) ||
         std::any_of(out.row_ids.begin(), out.row_ids.end(), [](int64_t id) { return id < 0; })))
        out.row_ids.clear();
    const std::string loss = MetadataValue(table, kTestPredictionsLossKey);
    // A missing or unreadable loss must not appear as a perfect zero in Results.
    out.test_loss = NAN;
    if (!loss.empty()) {
        char* end = nullptr;
        const float value = std::strtof(loss.c_str(), &end);
        if (end == loss.c_str() + loss.size() && std::isfinite(value)) out.test_loss = value;
    }
    const std::string seconds = MetadataValue(table, kTestPredictionsSecondsKey);
    if (!seconds.empty()) out.total_time_seconds = std::strtof(seconds.c_str(), nullptr);
    if (out.total_time_seconds > 0.0f) out.samples_per_second = static_cast<float>(static_cast<double>(out.total_samples) / out.total_time_seconds);
    out.partial = MetadataValue(table, kTestPredictionsPartialKey) == "true";
    out.is_complete = true;
    out.status_message = "Testing complete";
    return true;
}

namespace {

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// Keep each distinct label once. std::map preserves addresses on insertion,
// so both columns can reference the class numbers assigned after sorting.
using LabelIndex = std::map<std::string, int, std::less<>>;

std::vector<const int*> LabelRefs(const arrow::ChunkedArray& column, LabelIndex& index, bool integers) {
    std::vector<const int*> out;
    out.reserve(static_cast<size_t>(column.length()));
    const auto append = [&](std::string_view label) {
        auto it = index.find(label);
        if (it == index.end()) it = index.emplace(std::string(label), 0).first;
        out.push_back(&it->second);
    };
    for (const auto& chunk : column.chunks()) {
        const auto id = chunk->type_id();
        for (int64_t i = 0; i < chunk->length(); ++i) {
            if (chunk->IsNull(i)) {
                out.push_back(nullptr);
            } else if (id == arrow::Type::STRING || id == arrow::Type::LARGE_STRING) {
                const auto text = id == arrow::Type::STRING ? static_cast<const arrow::StringArray&>(*chunk).GetView(i)
                                                             : static_cast<const arrow::LargeStringArray&>(*chunk).GetView(i);
                if (text.empty()) out.push_back(nullptr);
                else append(text);
            } else if (id == arrow::Type::BOOL) {
                append(static_cast<const arrow::BooleanArray&>(*chunk).Value(i) ? "true" : "false");
            } else if (integers && id == arrow::Type::INT64) {
                append(std::to_string(static_cast<const arrow::Int64Array&>(*chunk).Value(i)));
            } else if (integers && id == arrow::Type::UINT64) {
                append(std::to_string(static_cast<const arrow::UInt64Array&>(*chunk).Value(i)));
            } else if (IsArrowNumber(id)) {
                const double v = ArrowNumberAt(*chunk, i);
                if (std::isnan(v)) {
                    out.push_back(nullptr);
                    continue;
                }
                char text[40];
                if (v == std::floor(v) && std::abs(v) < 1e15) std::snprintf(text, sizeof(text), "%lld", static_cast<long long>(v));
                else std::snprintf(text, sizeof(text), "%.10g", v);
                append(text);
            } else {
                const auto scalar = chunk->GetScalar(i);
                if (scalar.ok() && (*scalar)->is_valid) append((*scalar)->ToString());
                else out.push_back(nullptr);
            }
        }
    }
    return out;
}

}  // namespace

bool IsClassScoreColumn(const std::string& name) {
    return name.size() >= 6 && Lower(name.substr(0, 6)) == "score_";
}

bool MetricsFromColumns(const arrow::Table& table, const PredictionColumns& c, TestingMetrics& out, int64_t& left_out,
                        std::string& error) {
    out = TestingMetrics{};
    left_out = 0;
    const auto truth_column = table.GetColumnByName(c.truth);
    const auto predicted_column = table.GetColumnByName(c.predicted);
    if (!truth_column || !predicted_column) {
        error = "pick a true column and a predicted column";
        return false;
    }
    const size_t rows = static_cast<size_t>(table.num_rows());
    std::vector<char> asked;  // empty: every row
    if (!c.rows.empty()) {
        asked.assign(rows, 0);
        for (const int64_t row : c.rows)
            if (row >= 0 && static_cast<size_t>(row) < rows) asked[static_cast<size_t>(row)] = 1;
    }
    if (c.numbers) {
        NumericColumn truth{truth_column}, predicted{predicted_column};
        if (!truth.ValidFor(table) || !predicted.ValidFor(table)) {
            error = "'" + (!truth.ValidFor(table) ? c.truth : c.predicted) + "' is not a number column";
            return false;
        }
        RegressionErrors errors;
        for (size_t i = 0; i < rows; ++i) {
            const double actual = truth.Next();
            const double estimate = predicted.Next();
            if (!asked.empty() && !asked[i]) continue;
            if (!std::isfinite(actual) || !std::isfinite(estimate)) {
                ++left_out;
                continue;
            }
            // Mapped columns historically pass through Float32 predictions
            // before the saved-table reader computes each difference in double.
            out.regression_truth.push_back(static_cast<float>(actual));
            out.regression_predictions.push_back(static_cast<float>(estimate));
            out.row_ids.push_back(static_cast<int64_t>(i));
            errors.Add(out.regression_truth.back(), out.regression_predictions.back());
        }
        if (out.row_ids.empty()) {
            error = "no row has both a true and a predicted value";
            return false;
        }
        errors.Finish(out, 1);
        out.total_samples = static_cast<int64_t>(out.row_ids.size());
        out.source_dataset = c.dataset;
        out.is_complete = true;
        out.status_message = "Testing complete";
        out.test_loss = NAN;
        return true;
    }

    {
        if (truth_column->length() != table.num_rows() || predicted_column->length() != table.num_rows()) {
            error = "the label columns must have one value per row";
            return false;
        }
        std::vector<int64_t> row_ids;
        const auto truth_type = truth_column->type()->id(), predicted_type = predicted_column->type()->id();
        const bool integers = arrow::is_integer(truth_type) && arrow::is_integer(predicted_type);
        LabelIndex index;
        const auto truth = LabelRefs(*truth_column, index, integers);
        const auto predicted = LabelRefs(*predicted_column, index, integers);
        if (index.size() < 2) {
            error = index.empty() ? "no row has both a true and a predicted label" : "only one class (" + index.begin()->first + ") in the two columns";
            return false;
        }
        if (index.size() > 1000) {
            error = std::to_string(index.size()) + " different labels: pick class columns, or read the columns as numbers";
            return false;
        }
        std::vector<std::string> names;
        names.reserve(index.size());
        for (const auto& entry : index) names.push_back(entry.first);
        if (IsArrowNumber(truth_type) && IsArrowNumber(predicted_type)) {
            std::sort(names.begin(), names.end(), [integers](const std::string& a, const std::string& b) {
                if (!integers) return std::strtod(a.c_str(), nullptr) < std::strtod(b.c_str(), nullptr);
                if ((a.front() == '-') != (b.front() == '-')) return a.front() == '-';
                return a.front() == '-' ? std::stoll(a) < std::stoll(b) : std::stoull(a) < std::stoull(b);
            });
        }
        for (size_t i = 0; i < names.size(); ++i) index.at(names[i]) = static_cast<int>(i);
        const int classes = static_cast<int>(names.size());

        // Scores: one per class (score_<class> columns go in class order), or one for two classes.
        std::vector<std::string> score_names = c.scores;
        if (score_names.size() == names.size()) {
            std::vector<std::string> ordered(names.size());
            bool by_name = true;
            for (const auto& s : score_names) {
                const auto it = index.find(IsClassScoreColumn(s) ? s.substr(6) : std::string());
                if (it == index.end() || !ordered[static_cast<size_t>(it->second)].empty()) by_name = false;
                else ordered[static_cast<size_t>(it->second)] = s;
            }
            if (by_name) score_names = std::move(ordered);
        } else if (score_names.size() == 1 && classes != 2) {
            error = "one score column fits two classes; these columns have " + std::to_string(classes) +
                    ": pick one score column per class";
            return false;
        } else if (score_names.size() > 1) {
            error = std::to_string(score_names.size()) + " score columns for " + std::to_string(classes) + " classes";
            return false;
        }
        std::vector<NumericColumn> scores;
        scores.reserve(score_names.size());
        for (const auto& name : score_names) {
            scores.push_back({table.GetColumnByName(name)});
            if (!scores.back().ValidFor(table)) {
                error = "'" + name + "' is not a number column";
                return false;
            }
        }
        int positive = 1;
        if (scores.size() == 1 && !c.positive.empty()) {
            const auto it = index.find(c.positive);
            if (it == index.end()) {
                error = "the positive class '" + c.positive + "' is not a label of these columns";
                return false;
            }
            positive = it->second;
        }

        std::vector<int> gt, pred;
        std::vector<float> confidence, probabilities;
        std::vector<double> row_scores(scores.size());
        for (size_t i = 0; i < rows; ++i) {
            bool missing = !truth[i] || !predicted[i];
            // Advance every cursor even on a row that will be discarded.
            for (size_t j = 0; j < scores.size(); ++j) {
                row_scores[j] = scores[j].Next();
                missing = missing || !std::isfinite(row_scores[j]);
            }
            if (!asked.empty() && !asked[i]) continue;
            if (missing) {
                ++left_out;
                continue;
            }
            gt.push_back(*truth[i]);
            pred.push_back(*predicted[i]);
            row_ids.push_back(static_cast<int64_t>(i));
            if (scores.size() == 1) {
                const double s = row_scores[0];
                probabilities.push_back(static_cast<float>(positive == 1 ? 1.0 - s : s));
                probabilities.push_back(static_cast<float>(positive == 1 ? s : 1.0 - s));
            } else {
                for (const double score : row_scores) probabilities.push_back(static_cast<float>(score));
            }
            confidence.push_back(scores.empty() ? 1.0f : probabilities[probabilities.size() - static_cast<size_t>(classes) + static_cast<size_t>(pred.back())]);
        }
        if (gt.empty()) {
            error = "no row has both a true and a predicted label";
            return false;
        }
        // These vectors are already in test-row order. Avoid serializing
        // into an Arrow table and decoding its columns and label metadata.
        out.source_dataset = c.dataset;
        out.row_ids = std::move(row_ids);
        out.ground_truth = std::move(gt);
        out.predictions = std::move(pred);
        out.confidences = std::move(confidence);
        out.class_probabilities = std::move(probabilities);
        out.probability_classes = scores.empty() ? 0 : classes;
        out.confusion_matrix.Resize(classes);
        out.confusion_matrix.class_names = std::move(names);
    }
    out.total_samples = static_cast<int64_t>(out.ground_truth.size());
    for (size_t i = 0; i < out.ground_truth.size(); ++i) {
        out.confusion_matrix.Add(out.ground_truth[i], out.predictions[i]);
        if (out.ground_truth[i] == out.predictions[i]) ++out.correct_predictions;
    }
    FinishClassifierMetrics(out);
    out.is_complete = true;
    out.status_message = "Testing complete";
    out.test_loss = NAN;  // a table of predictions carries no loss
    return true;
}

namespace {
// Preserve the 21st distinct integer even when adjacent labels would round
// to the same double. Other supported integer widths fit exactly in double.
template <typename Array>
bool ManyIntegerLabels(const arrow::ChunkedArray& column) {
    std::vector<uint64_t> distinct;
    for (const auto& chunk : column.chunks()) {
        const auto& values = static_cast<const Array&>(*chunk);
        for (int64_t i = 0; i < values.length(); ++i) {
            if (values.IsNull(i)) continue;
            const auto value = static_cast<uint64_t>(values.Value(i));
            if (std::find(distinct.begin(), distinct.end(), value) == distinct.end()) {
                distinct.push_back(value);
                if (distinct.size() > 20) return true;
            }
        }
    }
    return false;
}
}  // namespace

PredictionColumns GuessPredictionColumns(const arrow::Table& table) {
    PredictionColumns c;
    const auto& fields = table.schema()->fields();
    const auto find = [&](std::initializer_list<const char*> exact, std::initializer_list<const char*> parts) {
        for (const char* name : exact)
            for (const auto& f : fields)
                if (Lower(f->name()) == name) return f->name();
        for (const char* part : parts)
            for (const auto& f : fields)
                if (Lower(f->name()).find(part) != std::string::npos) return f->name();
        return std::string();
    };
    c.predicted = find({"predicted_class", "predicted_value", "predicted", "prediction", "y_pred"}, {"pred"});
    for (const auto& f : fields) {
        const std::string lower = Lower(f->name());
        if (f->name() == c.predicted || lower.find("pred") != std::string::npos) continue;
        if (lower == "true_class" || lower == "true_value" || lower == "y_true" || lower == "true" || lower == "actual" ||
            lower == "label" || lower == "target" || lower == "y") {
            c.truth = f->name();
            break;
        }
    }
    if (c.truth.empty()) c.truth = find({}, {"true", "actual", "label", "target"});
    if (c.truth == c.predicted) c.truth.clear();
    for (const auto& f : fields)
        if (IsClassScoreColumn(f->name()) && IsArrowNumber(f->type()->id()) &&
            f->name() != c.truth && f->name() != c.predicted)
            c.scores.push_back(f->name());
    if (c.scores.empty()) {
        const std::string one = find({"score", "probability", "prob", "proba"}, {});
        if (!one.empty()) c.scores.push_back(one);
    }
    if (!c.truth.empty() && !c.predicted.empty()) {
        NumericColumn truth{table.GetColumnByName(c.truth)}, predicted{table.GetColumnByName(c.predicted)};
        if (truth.ValidFor(table) && predicted.ValidFor(table)) {
            const auto type = truth.values->type()->id();
            if (type == arrow::Type::INT64) {
                c.numbers = ManyIntegerLabels<arrow::Int64Array>(*truth.values);
            } else if (type == arrow::Type::UINT64) {
                c.numbers = ManyIntegerLabels<arrow::UInt64Array>(*truth.values);
            } else {
                std::vector<double> distinct;
                for (int64_t i = 0; i < table.num_rows(); ++i) {
                    const double v = truth.Next();
                    if (std::isnan(v)) continue;
                    if (std::find(distinct.begin(), distinct.end(), v) == distinct.end()) distinct.push_back(v);
                    if (v != std::floor(v) || distinct.size() > 20) {
                        c.numbers = true;
                        break;
                    }
                }
            }
        }
    }
    if (c.numbers) c.scores.clear();
    return c;
}

}  // namespace cyxwiz
