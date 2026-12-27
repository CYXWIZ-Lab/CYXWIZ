#include "cox_model_operator.h"

#include "feature_matrix_utils.h"
#include "tree_classification_utils.h"

#include "../concordance_index.h"
#include "../explore_presentation.h"
#include "../split_partitioning.h"
#include "../time_to_event_target.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace cyxwiz {

namespace {

// NaN (a feature left out of the fit, or set to 0 by the L1 part, has no
// standard error, z or p-value) is null.
std::shared_ptr<arrow::Array> DoubleArray(const std::vector<double>& values) {
    arrow::DoubleBuilder builder;
    for (const double v : values) (void)(std::isnan(v) ? builder.AppendNull() : builder.Append(v));
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    return array;
}

// A column's values as float64 (NaN: missing or not a number).
std::vector<double> NumbersOf(const arrow::Table& table, const std::string& name) {
    std::vector<double> values;
    const auto column = table.GetColumnByName(name);
    if (!column) return values;
    std::vector<int64_t> rows(static_cast<size_t>(table.num_rows()));
    std::iota(rows.begin(), rows.end(), int64_t{0});
    ColumnNumbersAt(*column, 0, rows, values);
    return values;
}

}  // namespace

bool CoxModelOperator::Configure(const std::map<std::string, std::string>& params, std::string& error) {
    feature_cols_.clear();
    time_col_.clear();
    event_col_.clear();
    prediction_col_ = "risk";
    model_path_.clear();
    options_ = CoxFitOptions{};
    if (const auto it = params.find("feature_cols"); it != params.end()) ParseCommaList(it->second, feature_cols_);
    if (const auto it = params.find("target_col"); it != params.end()) time_col_ = TrimAscii(it->second);
    if (const auto it = params.find("event_column"); it != params.end()) event_col_ = TrimAscii(it->second);
    if (time_col_.empty()) return error = GetName() + ": choose the Time column", false;
    if (event_col_.empty()) return error = GetName() + ": choose the Event column (1 = the event happened, 0 = censored)", false;
    if (time_col_ == event_col_) return error = GetName() + ": the Time and Event columns must differ", false;
    if (const auto it = params.find("prediction_col"); it != params.end() && !TrimAscii(it->second).empty())
        prediction_col_ = TrimAscii(it->second);
    if (const auto it = params.find("model_path"); it != params.end()) model_path_ = TrimAscii(it->second);
    if (!ParseDoubleParam(params, "penalizer", options_.penalizer, GetName(), error)) return false;
    if (!ParseDoubleParam(params, "l1_ratio", options_.l1_ratio, GetName(), error)) return false;
    if (!ParseIntParam(params, "max_iter", options_.max_iter, GetName(), error)) return false;
    if (!ParseDoubleParam(params, "tol", options_.tol, GetName(), error)) return false;
    if (!(options_.penalizer >= 0.0) || !std::isfinite(options_.penalizer))
        return error = GetName() + ": penalizer must be 0 or more", false;
    if (!(options_.l1_ratio >= 0.0 && options_.l1_ratio <= 1.0))
        return error = GetName() + ": l1_ratio must be between 0 and 1", false;
    if (options_.max_iter < 1) return error = GetName() + ": max_iter must be >= 1", false;
    if (!(options_.tol > 0.0)) return error = GetName() + ": tol must be > 0", false;
    if (const auto it = params.find("ties"); it != params.end() && !TrimAscii(it->second).empty()) {
        if (!ParseCoxTies(ToLowerAscii(TrimAscii(it->second)), options_.ties))
            return error = GetName() + ": ties must be efron or breslow", false;
    }
    return true;
}

arrow::Result<std::shared_ptr<arrow::Table>> CoxModelOperator::Apply(const std::shared_ptr<arrow::Table>& input) {
    coefficients_.reset();
    outcome_.clear();
    if (!input) return arrow::Status::Invalid(GetName() + ": input table is null");
    if (input->schema()->GetFieldIndex(prediction_col_) >= 0)
        return arrow::Status::Invalid(GetName() + ": the risk column '" + prediction_col_ + "' is already in the table");

    // Features: every number column but the time, the event and the run's own columns.
    std::vector<std::string> features;
    if (feature_cols_.empty()) {
        ARROW_RETURN_NOT_OK(ResolveFeatureColumns(input, {}, time_col_, GetName(), features));
        features.erase(std::remove(features.begin(), features.end(), event_col_), features.end());
        if (features.empty())
            return arrow::Status::Invalid(GetName() + ": no number column is left for features besides the time and "
                                                      "the event");
    } else {
        ARROW_RETURN_NOT_OK(ResolveFeatureColumns(input, feature_cols_, time_col_, GetName(), features));
        for (const auto& name : features)
            if (name == time_col_ || name == event_col_)
                return arrow::Status::Invalid(GetName() + ": '" + name + "' is the time or the event, not a feature");
    }

    // The rows it learns from: the Train rows when a Data Split marked them.
    ARROW_ASSIGN_OR_RAISE(const auto train, TrainRowsOf(input));
    const bool split = input->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    const std::string where = split ? "the Train rows" : "";
    TimeToEventCounts counts;
    std::string error;
    if (!CheckTimeToEventTable(*train, time_col_, event_col_, counts, error))
        return arrow::Status::Invalid(GetName() + ": " + error);
    const TimeToEventCheck words(time_col_, event_col_);
    if (std::string problem = words.Problem(counts, where); !problem.empty())
        return arrow::Status::Invalid(GetName() + ": " + problem);

    // The fit is float64 (cox_model.h), but ReadFeatureMatrix reads the
    // features as float32, as for every classic model node: the coefficients
    // are lifelines' on the float32-rounded features.
    ClassicMatrix x;
    int64_t n = 0;
    ARROW_RETURN_NOT_OK(ReadFeatureMatrix(train, features, GetName(), x, n, GetCancellationQuery()));
    if (n <= 0) return arrow::Status::Invalid(GetName() + ": " + (split ? "the Train rows are empty" : "the table has no rows"));
    const std::vector<double> times = NumbersOf(*train, time_col_);
    const std::vector<double> events = NumbersOf(*train, event_col_);
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));

    const CoxFit fit = FitCoxModel(x, times, events, options_, features);
    if (!fit.success)
        return arrow::Status::Invalid(GetName() + ": " + fit.error + (split ? " (in the Train rows)" : ""));
    if (!fit.converged) spdlog::warn("CoxModel: {}", fit.not_converged);
    // A feature with one value in every fitted row is left out (coefficient
    // 0), and said so in the outcome line and the log.
    const std::string left_out = CoxLeftOutNote(fit, features);
    if (!left_out.empty()) spdlog::warn("{}: {}{}", GetName(), left_out, split ? " (in the Train rows)" : "");

    // Every row's risk, and the C-index of each part.
    ClassicMatrix all_x;
    int64_t all_n = 0;
    ARROW_RETURN_NOT_OK(ReadFeatureMatrix(input, features, GetName(), all_x, all_n, GetCancellationQuery()));
    const std::vector<double> risk = CoxLogPartialHazard(all_x, fit.coef, fit.mean);
    const std::vector<double> all_times = NumbersOf(*input, time_col_);
    const std::vector<double> all_events = NumbersOf(*input, event_col_);
    const std::vector<double> partition = split ? NumbersOf(*input, kSplitPartitionColumn) : std::vector<double>{};

    nlohmann::json c_index = nlohmann::json::object();
    const char* part_names[3] = {"train", "validation", "test"};
    std::string parts;
    for (int part = 0; part < (split ? 3 : 1); ++part) {
        std::vector<double> t, e, r;
        for (size_t i = 0; i < risk.size(); ++i) {
            if (split && partition[i] != static_cast<double>(part)) continue;
            // Rows a C-index can read: a time above 0, an event 0 / 1 and a risk.
            if (!(all_times[i] > 0.0) || !std::isfinite(all_times[i]) || !std::isfinite(risk[i])) continue;
            if (all_events[i] != 0.0 && all_events[i] != 1.0) continue;
            t.push_back(all_times[i]);
            e.push_back(all_events[i]);
            r.push_back(risk[i]);
        }
        if (t.empty()) continue;
        const ConcordanceResult result = ConcordanceIndex(t, e, r);
        if (result.index) c_index[part_names[part]] = *result.index;
        const std::string label = !split ? "C-index " : part == 0 ? "Train C-index " : part == 1 ? "validation " : "test ";
        parts += (parts.empty() ? "" : " \xC2\xB7 ") + label + DescribeConcordance(result) + " (" +
                 explore_view::Number(t.size()) + " rows)";
    }
    // The count once: "5 iterations", or the words of a fit that stopped short.
    outcome_ = parts + " \xC2\xB7 " + (fit.converged ? CoxIterations(fit.iterations) : fit.not_converged);
    // How many coefficients the L1 part set to exactly 0 ("1 of 3
    // coefficients is 0"), before the features left out.
    if (const std::string zeroed = CoxZeroedNote(fit); !zeroed.empty()) outcome_ += " \xC2\xB7 " + zeroed;
    if (!left_out.empty()) outcome_ += " \xC2\xB7 " + left_out;

    // The coefficients table.
    arrow::StringBuilder names;
    for (const auto& feature : features) ARROW_RETURN_NOT_OK(names.Append(feature));
    std::shared_ptr<arrow::Array> name_array;
    ARROW_RETURN_NOT_OK(names.Finish(&name_array));
    const auto schema = arrow::schema({arrow::field("feature", arrow::utf8()), arrow::field("coefficient", arrow::float64()),
                                       arrow::field("hazard_ratio", arrow::float64()),
                                       arrow::field("standard_error", arrow::float64()), arrow::field("z", arrow::float64()),
                                       arrow::field("p_value", arrow::float64())});
    coefficients_ = arrow::Table::Make(schema, {name_array, DoubleArray(fit.coef), DoubleArray(fit.hazard_ratio),
                                                DoubleArray(fit.standard_error), DoubleArray(fit.z),
                                                DoubleArray(fit.p_value)});

    if (!model_path_.empty()) {
        ClassicTrainingData data;
        data.features = features;
        // The features left out of the fit, by name, to describe the model:
        // their coefficient is 0, so they add nothing to a risk it gives.
        std::vector<std::string> left_out_names;
        for (const size_t k : fit.left_out) left_out_names.push_back(features[k]);
        const nlohmann::json parameters = {
            {"coef", fit.coef},
            {"mean", fit.mean},
            {"left_out", left_out_names},
            {"sd", fit.sd},
            {"standard_error", fit.standard_error},
            {"penalizer", options_.penalizer},
            {"l1_ratio", options_.l1_ratio},
            {"ties", CoxTiesName(options_.ties)},
            {"time_column", time_col_},
            {"event_column", event_col_},
            {"log_likelihood", fit.log_likelihood},
            {"penalised_log_likelihood", fit.penalised_log_likelihood},
            {"rows", fit.rows},
            {"events", fit.events},
            {"n_iter", fit.iterations},
            {"converged", fit.converged},
            {"c_index", c_index},
        };
        if (!SaveClassicModelArtifact(model_path_, GetName(), data, parameters, &error))
            return arrow::Status::IOError(GetName() + ": failed to save the model: " + error);
    }
    // The features named, and how many of them the fit left out.
    const std::string feature_count = std::to_string(features.size()) + (features.size() == 1 ? " feature" : " features") +
                                      (fit.left_out.empty() ? std::string()
                                                            : " (" + std::to_string(fit.left_out.size()) + " left out)");
    // The L1 share is named only when the penalizer has an L1 part.
    if (options_.l1_ratio > 0.0 && options_.penalizer > 0.0)
        spdlog::info("CoxModel: fit {} rows ({} events) x {}, {} ties, penalizer {} (L1 share {}, {} of the fitted "
                     "coefficients 0) in {}: {}",
                     fit.rows, fit.events, feature_count, CoxTiesName(options_.ties), options_.penalizer,
                     options_.l1_ratio, fit.zeroed.size(), CoxIterations(fit.iterations), parts);
    else
        spdlog::info("CoxModel: fit {} rows ({} events) x {}, {} ties, penalizer {} in {}: {}", fit.rows, fit.events,
                     feature_count, CoxTiesName(options_.ties), options_.penalizer, CoxIterations(fit.iterations),
                     parts);
    return AppendNumericPredictions(input, prediction_col_, risk, GetName());
}

}  // namespace cyxwiz
