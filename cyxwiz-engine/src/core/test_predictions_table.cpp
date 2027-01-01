#include "test_predictions_table.h"

#include "arrow_number.h"

#include <arrow/api.h>
#include <arrow/util/key_value_metadata.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {

std::shared_ptr<arrow::Array> Finish(arrow::ArrayBuilder& builder) {
    std::shared_ptr<arrow::Array> array;
    if (!builder.Finish(&array).ok()) return nullptr;
    return array;
}

// The row_id column first, when the source knows one row per sample, then
// the file column when it names each row's file.
bool AddRowIds(const TestPredictionsSource& source, size_t rows, std::vector<std::shared_ptr<arrow::Field>>& fields,
               std::vector<std::shared_ptr<arrow::Array>>& columns) {
    if (source.row_ids.size() != rows) return true;
    arrow::Int64Builder ids;
    if (!ids.AppendValues(source.row_ids).ok()) return false;
    fields.push_back(arrow::field("row_id", arrow::int64()));
    columns.push_back(Finish(ids));
    if (!columns.back()) return false;
    if (source.files.size() != rows) return true;
    arrow::StringBuilder files;
    if (!files.AppendValues(source.files).ok()) return false;
    fields.push_back(arrow::field("file", arrow::utf8()));
    columns.push_back(Finish(files));
    return columns.back() != nullptr;
}

std::shared_ptr<arrow::Table> MakeTable(const TestPredictionsSource& source, const std::vector<std::string>& class_names,
                                        std::vector<std::shared_ptr<arrow::Field>> fields,
                                        const std::vector<std::shared_ptr<arrow::Array>>& columns) {
    for (const auto& column : columns) {
        if (!column) return nullptr;
    }
    std::vector<std::string> keys, values;
    const auto put = [&](const char* key, std::string value) {
        keys.emplace_back(key);
        values.push_back(std::move(value));
    };
    if (!source.dataset.empty()) put(kTestPredictionsSourceKey, source.dataset);
    if (!class_names.empty()) {
        std::string joined;
        bool multiline = false;
        for (size_t i = 0; i < class_names.size(); ++i) {
            if (i) joined.push_back('\n');
            const auto& name = class_names[i];
            if (name.find_first_of("\r\n") == std::string::npos) {
                joined += name;
            } else {
                multiline = true;
                for (char ch : name) joined += ch == '\r' || ch == '\n' ? ' ' : ch;
            }
        }
        put(kTestPredictionsClassNamesKey, std::move(joined));
        if (multiline) put(kTestPredictionsClassNamesJsonKey, nlohmann::json(class_names).dump());
    }
    // Every digit of a Float32: a small loss is no 0.
    const auto exact = [](double value) {
        char digits[32];
        std::snprintf(digits, sizeof(digits), "%.9g", value);
        return std::string(digits);
    };
    if (source.loss && std::isfinite(*source.loss)) put(kTestPredictionsLossKey, exact(*source.loss));
    if (source.seconds > 0.0) put(kTestPredictionsSecondsKey, std::to_string(source.seconds));
    if (source.mae && std::isfinite(*source.mae)) put(kTestPredictionsMaeKey, exact(*source.mae));
    if (source.partial) put(kTestPredictionsPartialKey, "true");
    if (source.model_serial != 0) put(kTestPredictionsModelSerialKey, std::to_string(source.model_serial));
    std::shared_ptr<arrow::KeyValueMetadata> metadata;
    if (!keys.empty()) metadata = arrow::key_value_metadata(keys, values);
    return arrow::Table::Make(arrow::schema(std::move(fields), metadata), columns);
}

}  // namespace

std::shared_ptr<arrow::Table> BuildTestPredictionsTable(const std::vector<int>& ground_truth,
                                                        const std::vector<int>& predictions,
                                                        const std::vector<float>& confidences,
                                                        const std::vector<float>& class_probabilities,
                                                        int probability_classes,
                                                        const std::vector<std::string>& class_names,
                                                        const TestPredictionsSource& source) {
    const size_t rows = ground_truth.size();
    if (rows == 0 || predictions.size() != rows || confidences.size() != rows) return nullptr;
    const size_t classes = probability_classes > 1 ? static_cast<size_t>(probability_classes) : 0;
    const bool with_scores = classes > 0 && class_probabilities.size() == rows * classes;

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    if (!AddRowIds(source, rows, fields, columns)) return nullptr;

    arrow::Int64Builder truth;
    arrow::Int64Builder predicted;
    arrow::DoubleBuilder confidence;
    for (size_t i = 0; i < rows; ++i) {
        if (!truth.Append(ground_truth[i]).ok() || !predicted.Append(predictions[i]).ok() ||
            !confidence.Append(confidences[i]).ok()) {
            return nullptr;
        }
    }
    fields.push_back(arrow::field("true_class", arrow::int64()));
    fields.push_back(arrow::field("predicted_class", arrow::int64()));
    fields.push_back(arrow::field("confidence", arrow::float64()));
    columns.push_back(Finish(truth));
    columns.push_back(Finish(predicted));
    columns.push_back(Finish(confidence));

    if (with_scores) {
        // Binary: the positive class's probability; multi-class: one per class.
        const size_t first = classes == 2 ? 1 : 0;
        std::set<std::string> used = {"row_id", "true_class", "predicted_class", "confidence"};
        for (size_t c = first; c < classes; ++c) {
            std::string name = classes == 2 ? "score" : "score_" + std::to_string(c);
            if (classes > 2 && c < class_names.size() && !class_names[c].empty() &&
                !used.count("score_" + class_names[c])) {
                name = "score_" + class_names[c];
            }
            // The index fallback can itself be an earlier class's literal name.
            while (!used.insert(name).second) name += "_";
            arrow::DoubleBuilder score;
            for (size_t i = 0; i < rows; ++i) {
                if (!score.Append(class_probabilities[i * classes + c]).ok()) return nullptr;
            }
            fields.push_back(arrow::field(name, arrow::float64()));
            columns.push_back(Finish(score));
        }
    }
    return MakeTable(source, class_names, std::move(fields), columns);
}

std::shared_ptr<arrow::Table> BuildRegressionPredictionsTable(const std::vector<float>& truth,
                                                              const std::vector<float>& predicted, int width,
                                                              const TestPredictionsSource& source,
                                                              const std::vector<float>& row_errors) {
    const bool values = width >= 1 && !truth.empty() && truth.size() == predicted.size() && truth.size() % static_cast<size_t>(width) == 0;
    if (!values && (row_errors.empty() || !truth.empty())) return nullptr;
    const size_t targets = values ? static_cast<size_t>(width) : 0;
    const size_t rows = values ? truth.size() / targets : row_errors.size();

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    if (!AddRowIds(source, rows, fields, columns)) return nullptr;
    if (row_errors.size() == rows) {
        arrow::DoubleBuilder errors;
        for (const float error : row_errors)
            if (!errors.Append(error).ok()) return nullptr;
        fields.push_back(arrow::field("row_error", arrow::float64()));
        columns.push_back(Finish(errors));
    }
    for (size_t t = 0; t < targets; ++t) {
        const std::string suffix = targets == 1 ? "_value" : "_" + std::to_string(t);
        arrow::DoubleBuilder true_values;
        arrow::DoubleBuilder predicted_values;
        arrow::DoubleBuilder errors;
        for (size_t i = 0; i < rows; ++i) {
            const double y = truth[i * targets + t];
            const double p = predicted[i * targets + t];
            if (!true_values.Append(y).ok() || !predicted_values.Append(p).ok() || !errors.Append(p - y).ok())
                return nullptr;
        }
        fields.push_back(arrow::field("true" + suffix, arrow::float64()));
        fields.push_back(arrow::field("predicted" + suffix, arrow::float64()));
        fields.push_back(arrow::field(targets == 1 ? "error" : "error_" + std::to_string(t), arrow::float64()));
        columns.push_back(Finish(true_values));
        columns.push_back(Finish(predicted_values));
        columns.push_back(Finish(errors));
    }
    return MakeTable(source, {}, std::move(fields), columns);
}


// A column of whole numbers (a class index, a row id); false when it is not a
// number column, has a missing value or a fraction.
bool ReadPredictionIntegers(const arrow::Table& table, const std::string& name, std::vector<int64_t>& out) {
    const auto column = table.GetColumnByName(name);
    if (!column || !IsArrowNumber(column->type()->id()) || column->length() != table.num_rows()) return false;
    out.clear();
    out.reserve(static_cast<size_t>(column->length()));
    for (const auto& chunk : column->chunks()) {
        for (int64_t i = 0; i < chunk->length(); ++i) {
            if (chunk->IsNull(i)) return false;
            // A double cannot preserve every integer above 2^53.
            if (chunk->type_id() == arrow::Type::INT64) {
                out.push_back(static_cast<const arrow::Int64Array&>(*chunk).Value(i));
            } else if (chunk->type_id() == arrow::Type::UINT64) {
                const auto id = static_cast<const arrow::UInt64Array&>(*chunk).Value(i);
                if (id > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
                out.push_back(static_cast<int64_t>(id));
            } else {
                const double v = ArrowNumberAt(*chunk, i);
                if (!std::isfinite(v) || v < -0x1p63 || v >= 0x1p63 || v != std::floor(v)) return false;
                out.push_back(static_cast<int64_t>(v));
            }
        }
    }
    return true;
}

uint64_t TestPredictionsModelSerial(const arrow::Table& table) {
    const auto metadata = table.schema()->metadata();
    if (!metadata) return 0;
    const int at = metadata->FindKey(kTestPredictionsModelSerialKey);
    if (at < 0) return 0;
    try {
        return std::stoull(metadata->value(at));
    } catch (const std::exception&) {
        return 0;
    }
}

}  // namespace cyxwiz
