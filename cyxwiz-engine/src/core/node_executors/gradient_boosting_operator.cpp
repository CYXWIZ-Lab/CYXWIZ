#include "gradient_boosting_operator.h"
#include "../arrow_number.h"
#include "../explore_presentation.h"
#include "../profiler_trace.h"
#include "../split_partitioning.h"
#include "classic_model_common.h"
#include "dense_feature_memory_preflight.h"
#include "feature_matrix_utils.h"
#include "part_scores.h"
#include "time_to_event_step.h"
#include "tree_classification_utils.h"
#include "tree_model_artifact.h"

#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

// The target column of `table` for the numbers objective: a column of
// numbers. A text (or any other) column is refused in words that name the
// objective.
arrow::Result<std::shared_ptr<arrow::ChunkedArray>> NumberTargetColumn(
    const arrow::Table& table,
    const std::string& target_col,
    const std::string& op_name) {
    auto column = table.GetColumnByName(target_col);
    if (!column) {
        return arrow::Status::KeyError(
            op_name + ": target column '" + target_col + "' not found");
    }
    if (!IsArrowNumber(column->type()->id())) {
        return arrow::Status::TypeError(
            op_name + ": the numbers objective needs a target column of numbers; '" +
            target_col + "' holds " + column->type()->ToString());
    }
    return column;
}

// The numbers objective's targets (TOFIX274 274.2b1): a number in every row
// of `table` (the Train rows of a split table), as the classes objective
// needs a label in every row. `rows_note` ends the error, as
// ReadClassificationLabels' does.
arrow::Status ReadNumberTargets(const arrow::Table& table,
                                const std::string& target_col,
                                const std::string& op_name,
                                const std::string& rows_note,
                                std::vector<double>& targets) {
    ARROW_ASSIGN_OR_RAISE(const auto column, NumberTargetColumn(table, target_col, op_name));
    targets = ArrowNumbers(column);
    for (const double target : targets) {
        if (!std::isfinite(target)) {
            return arrow::Status::Invalid(
                op_name + ": target column contains rows with no number "
                "(empty, NaN or infinite)" + rows_note);
        }
    }
    return arrow::Status::OK();
}

// The RMSE of each part of `input` (part_scores.h), one predicted number per
// row in row order: "Train RMSE 0.412 (1,050 rows)", "validation 0.455 (225
// rows)", "test 0.461 (225 rows)", or "RMSE 0.412 (1,500 rows)" when no Data
// Split marked the rows. A row with no target number is not counted. RMSE has
// the target's scale, so it is written as explore_view::Figure writes a figure
// (four significant digits, whole numbers from 1000 up), not in three decimals.
arrow::Result<std::string> DescribeRmseOfEachPart(
    const std::shared_ptr<arrow::Table>& input,
    const std::string& target_col,
    const std::vector<double>& predictions,
    const std::string& op_name) {
    ARROW_ASSIGN_OR_RAISE(const auto column, NumberTargetColumn(*input, target_col, op_name));
    const std::vector<double> truth = ArrowNumbers(column);
    if (truth.size() != predictions.size()) {
        return arrow::Status::Invalid(
            op_name + ": prediction count does not match row count");
    }
    ARROW_ASSIGN_OR_RAISE(
        const PartScores scores,
        ScoreEachPart(input, "RMSE", [&](const std::vector<int64_t>& rows) {
            PartScore score;
            double squared = 0.0;
            for (const int64_t row : rows) {
                const size_t i = static_cast<size_t>(row);
                if (!std::isfinite(truth[i])) continue;
                const double difference = predictions[i] - truth[i];
                squared += difference * difference;
                ++score.rows;
            }
            if (score.rows > 0) {
                score.value = std::sqrt(squared / static_cast<double>(score.rows));
                score.text = explore_view::Figure(*score.value);
            }
            return score;
        }));
    return scores.line;
}

} // namespace

bool GradientBoostingClassifierOperator::Configure(
    const std::map<std::string, std::string>& params,
    std::string& error) {
    feature_cols_.clear();
    target_col_.clear();
    event_col_.clear();
    prediction_col_ = "prediction";
    model_path_.clear();
    objective_ = GradientBoostingObjective::Classes;
    options_ = GradientBoostingTrainingOptions{};

    auto objective = params.find("objective");
    if (objective != params.end() && !TrimAscii(objective->second).empty() &&
        !ParseGradientBoostingObjective(TrimAscii(objective->second), objective_)) {
        error = "GradientBoostingClassifier: objective must be classes, numbers or time_to_event, not '" +
                objective->second + "'";
        return false;
    }
    const bool time_to_event = objective_ == GradientBoostingObjective::TimeToEvent;

    auto fc = params.find("feature_cols");
    if (fc != params.end()) {
        ParseCommaList(fc->second, feature_cols_);
    }

    auto target = params.find("target_col");
    if (target != params.end()) {
        target_col_ = TrimAscii(target->second);
    }
    if (time_to_event) {
        auto event = params.find("event_column");
        if (event != params.end()) {
            event_col_ = TrimAscii(event->second);
        }
        const std::string problem = TimeToEventColumnsProblem(target_col_, event_col_);
        if (!problem.empty()) {
            error = "GradientBoostingClassifier: " + problem;
            return false;
        }
    } else if (target_col_.empty()) {
        error = "GradientBoostingClassifier: 'target_col' parameter is required";
        return false;
    }

    auto prediction = params.find("prediction_col");
    if (prediction != params.end() && !TrimAscii(prediction->second).empty()) {
        prediction_col_ = TrimAscii(prediction->second);
    }
    auto model_path = params.find("model_path");
    if (model_path != params.end() && !TrimAscii(model_path->second).empty()) {
        model_path_ = TrimAscii(model_path->second);
    }

    if (!ParseIntParam(params, "n_estimators", options_.n_estimators,
                       GetName(), error) ||
        !ParseDoubleParam(params, "learning_rate", options_.learning_rate,
                          GetName(), error) ||
        !ParseIntParam(params, "max_depth", options_.max_depth,
                       GetName(), error) ||
        !ParseIntParam(params, "min_samples_split",
                       options_.min_samples_split, GetName(), error) ||
        !ParseIntParam(params, "min_samples_leaf",
                       options_.min_samples_leaf, GetName(), error) ||
        !ParseDoubleParam(params, "l2", options_.l2, GetName(), error) ||
        !ParseDoubleParam(params, "subsample", options_.subsample,
                          GetName(), error) ||
        !ParseDoubleParam(params, "colsample", options_.colsample,
                          GetName(), error) ||
        !ParseIntParam(params, "seed", options_.seed, GetName(), error)) {
        return false;
    }
    // Min leaf weight belongs to time to event; the other objectives never read it.
    if (time_to_event &&
        !ParseDoubleParam(params, "min_child_weight", options_.min_child_weight,
                          GetName(), error)) {
        return false;
    }

    if (options_.n_estimators < 1) {
        error = "GradientBoostingClassifier: n_estimators must be >= 1";
        return false;
    }
    if (!(options_.learning_rate > 0.0)) {
        error = "GradientBoostingClassifier: learning_rate must be > 0";
        return false;
    }
    if (options_.max_depth < 1) {
        error = "GradientBoostingClassifier: max_depth must be >= 1";
        return false;
    }
    if (options_.min_samples_split < 2) {
        error = "GradientBoostingClassifier: min_samples_split must be >= 2";
        return false;
    }
    if (options_.min_samples_leaf < 1) {
        error = "GradientBoostingClassifier: min_samples_leaf must be >= 1";
        return false;
    }
    if (!(options_.l2 >= 0.0) || !std::isfinite(options_.l2)) {
        error = "GradientBoostingClassifier: l2 must be a number >= 0";
        return false;
    }
    if (!(options_.min_child_weight >= 0.0) || !std::isfinite(options_.min_child_weight)) {
        error = "GradientBoostingClassifier: min_child_weight must be a number >= 0";
        return false;
    }
    if (!(options_.subsample > 0.0 && options_.subsample <= 1.0)) {
        error = "GradientBoostingClassifier: subsample must be above 0 and at most 1";
        return false;
    }
    if (!(options_.colsample > 0.0 && options_.colsample <= 1.0)) {
        error = "GradientBoostingClassifier: colsample must be above 0 and at most 1";
        return false;
    }
    if (options_.seed < 0) {
        error = "GradientBoostingClassifier: seed must be >= 0";
        return false;
    }
    return true;
}

arrow::Result<std::shared_ptr<arrow::Table>>
GradientBoostingClassifierOperator::Apply(
    const std::shared_ptr<arrow::Table>& input) {
    CYXWIZ_PROFILE_ZONE("CyxWiz GradientBoostingClassifier Materializer");

    outcome_.clear();
    if (!input) {
        return arrow::Status::Invalid(
            "GradientBoostingClassifier: input table is null");
    }
    // Time to event asks for its risk column with its other columns, below.
    if (objective_ != GradientBoostingObjective::TimeToEvent) {
        ARROW_RETURN_NOT_OK(CheckPredictionColumn(*input, prediction_col_, GetName()));
    }

    auto report_progress = [&](std::string stage,
                               std::string message,
                               double progress,
                               uint64_t processed = 0,
                               uint64_t total = 0,
                               uint64_t memory = 0) {
        if (!progress_callback_) {
            return;
        }
        PipelineOperatorProgress event;
        event.stage = std::move(stage);
        event.message = std::move(message);
        event.progress = static_cast<float>(progress);
        event.processed_items = processed;
        event.total_items = total;
        event.estimated_memory_bytes = memory;
        progress_callback_(event);
    };

    report_progress("Resolving features",
                    "Resolving GradientBoosting feature columns",
                    0.05);
    const bool time_to_event = objective_ == GradientBoostingObjective::TimeToEvent;
    std::vector<std::string> resolved_features;
    if (time_to_event) {
        ARROW_RETURN_NOT_OK(ResolveTimeToEventFeatures(
            input, feature_cols_, target_col_, event_col_, prediction_col_,
            GetName(), resolved_features));
    } else {
        ARROW_RETURN_NOT_OK(ResolveFeatureColumns(
            input, feature_cols_, target_col_, GetName(), resolved_features));
    }

    // The rows it learns from: the Train rows when a Data Split marked them
    // (every row otherwise), of the columns it reads. It predicts every row.
    std::vector<std::string> fit_columns = resolved_features;
    fit_columns.push_back(target_col_);
    if (time_to_event) {
        fit_columns.push_back(event_col_);
    }
    ARROW_ASSIGN_OR_RAISE(auto train, TrainRowsOf(input, fit_columns));
    const bool split = input->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    if (split && train->num_rows() == 0) {
        return arrow::Status::Invalid(
            "GradientBoostingClassifier: the Train rows are empty");
    }

    // Besides the labels, scores and predictions: the tree learner keeps each feature's row order for
    // the whole fit and a working copy per tree (32-bit row indexes, so the two together are one
    // 8-byte column per feature), and its gradients and second derivatives. Time to event adds the event
    // column and what its gradients keep and work in (CoxRowGradients): at most eight columns.
    const uint64_t model_workspace_columns =
        static_cast<uint64_t>(options_.n_estimators) + 3ULL +
        static_cast<uint64_t>(resolved_features.size()) + 2ULL +
        (time_to_event ? 9ULL : 0ULL);
    ARROW_ASSIGN_OR_RAISE(auto preflight_estimate,
        EmitDenseFeatureMemoryPreflight(
            train,
            resolved_features,
            model_workspace_columns,
            GetName(),
            "reduce n_estimators, training rows, or feature columns; train "
            "on a sample first or use a future chunked boosting path",
            GetMaterializationMemoryContext(),
            progress_callback_));
    const uint64_t estimated_matrix_bytes =
        preflight_estimate.estimated_peak_bytes;
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));

    report_progress("Reading feature matrix",
                    "Reading GradientBoosting training feature matrix",
                    0.20,
                    0,
                    static_cast<uint64_t>(resolved_features.size()),
                    estimated_matrix_bytes);
    std::vector<std::vector<double>> features;
    int64_t n_samples = 0;
    ARROW_RETURN_NOT_OK(ReadFeatureMatrix(
        train, resolved_features, GetName(), features, n_samples,
        GetCancellationQuery()));
    if (n_samples <= 0) {
        return arrow::Status::Invalid(
            "GradientBoostingClassifier: input table has no rows");
    }
    report_progress("Feature matrix ready",
                    "GradientBoosting matrix ready: " +
                    std::to_string(n_samples) + " rows x " +
                    std::to_string(resolved_features.size()) + " features",
                    0.35,
                    static_cast<uint64_t>(n_samples),
                    static_cast<uint64_t>(n_samples),
                    estimated_matrix_bytes);

    // Classes gives each row a class; numbers and time to event a float64.
    const bool classes = objective_ == GradientBoostingObjective::Classes;
    const std::string rows_note = split ? " (in the Train rows)" : "";
    report_progress("Reading labels",
                    time_to_event ? "Reading GradientBoosting times and events"
                    : classes     ? "Reading GradientBoosting target labels"
                                  : "Reading GradientBoosting target numbers",
                    0.40,
                    0,
                    static_cast<uint64_t>(n_samples),
                    estimated_matrix_bytes);
    std::vector<int> labels;
    std::vector<double> targets;
    TimeToEventTargets times_and_events;
    std::vector<std::string> class_labels;
    bool numeric_labels = false;
    size_t target_rows = 0;
    switch (objective_) {
        case GradientBoostingObjective::Classes:
            ARROW_RETURN_NOT_OK(ReadClassificationLabels(
                train, target_col_, GetName(), labels, class_labels, numeric_labels,
                rows_note));
            target_rows = labels.size();
            break;
        case GradientBoostingObjective::Numbers:
            ARROW_RETURN_NOT_OK(ReadNumberTargets(
                *train, target_col_, GetName(), rows_note, targets));
            target_rows = targets.size();
            break;
        case GradientBoostingObjective::TimeToEvent:
            ARROW_RETURN_NOT_OK(ReadTimeToEventTargets(
                *train, target_col_, event_col_, split, GetName(), times_and_events));
            target_rows = times_and_events.times.size();
            break;
    }
    // The fit holds its matrix and its labels: the copy of the Train rows goes.
    train.reset();
    if (target_rows != static_cast<size_t>(n_samples)) {
        return arrow::Status::Invalid(
            "GradientBoostingClassifier: feature/label row mismatch");
    }

    GradientBoostingTrainer trainer(options_);
    GradientBoostingModel model;
    try {
        report_progress("Training model",
                        "Training GradientBoostingClassifier with " +
                        std::to_string(options_.n_estimators) +
                        " estimators",
                        0.55,
                        0,
                        static_cast<uint64_t>(options_.n_estimators),
                        estimated_matrix_bytes);
        switch (objective_) {
            case GradientBoostingObjective::Classes:
                model = trainer.Fit(features, labels, class_labels.size(),
                                    resolved_features, class_labels, numeric_labels);
                break;
            case GradientBoostingObjective::Numbers:
                model = trainer.FitNumbers(features, targets, resolved_features);
                break;
            case GradientBoostingObjective::TimeToEvent:
                model = trainer.FitTimeToEvent(features, times_and_events.times,
                                               times_and_events.events, resolved_features);
                break;
        }
    } catch (const std::exception& ex) {
        return arrow::Status::Invalid(ex.what());
    }
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));

    const uint64_t n_rows = static_cast<uint64_t>(input->num_rows());
    report_progress("Predicting rows",
                    "Generating GradientBoosting predictions for every row",
                    0.80,
                    0,
                    n_rows,
                    estimated_matrix_bytes);
    // Each objective predicts every row: from the fit's own matrix when it
    // is every row, in slices of the input when the fit read the Train rows.
    std::vector<int> predicted_classes;
    std::vector<double> predicted_numbers;
    if (!split) {
        if (classes) {
            predicted_classes = model.PredictClasses(features);
        } else {
            predicted_numbers = model.PredictNumbers(features);
        }
    } else {
        std::vector<std::vector<double>>().swap(features);
        if (classes) {
            ARROW_ASSIGN_OR_RAISE(predicted_classes, PredictInSlices<int>(
                input, resolved_features, GetName(), n_samples,
                [&model](const std::vector<std::vector<double>>& rows) {
                    return model.PredictClasses(rows);
                },
                GetCancellationQuery()));
        } else {
            ARROW_ASSIGN_OR_RAISE(predicted_numbers, PredictInSlices<double>(
                input, resolved_features, GetName(), n_samples,
                [&model](const std::vector<std::vector<double>>& rows) {
                    return model.PredictNumbers(rows);
                },
                GetCancellationQuery()));
        }
    }
    std::string outcome;
    switch (objective_) {
        case GradientBoostingObjective::Classes: {
            ARROW_ASSIGN_OR_RAISE(outcome, DescribeAccuracyOfEachPart(
                input, target_col_, model.ClassLabels(), predicted_classes, GetName()));
            break;
        }
        case GradientBoostingObjective::Numbers: {
            ARROW_ASSIGN_OR_RAISE(outcome, DescribeRmseOfEachPart(
                input, target_col_, predicted_numbers, GetName()));
            break;
        }
        case GradientBoostingObjective::TimeToEvent: {
            ARROW_ASSIGN_OR_RAISE(const PartScores scores, ScoreConcordanceOfEachPart(
                input, target_col_, event_col_, predicted_numbers));
            outcome = scores.line;
            break;
        }
    }
    AppendOutcomePart(outcome,
                      explore_view::Count(model.Trees().size(), "round", "rounds"));
    if (!model_path_.empty()) {
        report_progress("Saving artifact",
                        "Saving GradientBoosting model artifact",
                        0.88,
                        0,
                        1,
                        estimated_matrix_bytes);
        std::string error;
        if (!SaveGradientBoostingModelArtifact(model, model_path_, &error)) {
            return arrow::Status::IOError(
                "GradientBoostingClassifier: failed to save model artifact: " +
                error);
        }
    }
    spdlog::info(
        "GradientBoostingClassifier: fit {} {}rows x {} features, objective={}{}, "
        "estimators={}, max_depth={}, learning_rate={}; predicted {} rows: {}",
        n_samples,
        split ? "Train " : "",
        resolved_features.size(),
        GradientBoostingObjectiveName(objective_),
        classes ? ", classes=" + std::to_string(class_labels.size()) : std::string(),
        model.Trees().size(),
        model.MaxDepth(),
        options_.learning_rate,
        n_rows,
        outcome);

    report_progress("Appending predictions",
                    "Appending GradientBoosting predictions",
                    0.95,
                    n_rows,
                    n_rows,
                    estimated_matrix_bytes);
    std::shared_ptr<arrow::Table> out;
    if (classes) {
        ARROW_ASSIGN_OR_RAISE(out, AppendClassificationPredictions(
            input,
            prediction_col_,
            model.ClassLabels(),
            model.HasNumericLabels(),
            predicted_classes,
            GetName()));
    } else {
        ARROW_ASSIGN_OR_RAISE(out, AppendNumericPredictions(
            input, prediction_col_, predicted_numbers, GetName()));
    }
    outcome_ = std::move(outcome);
    report_progress("Complete",
                    "GradientBoostingClassifier materialization complete",
                    1.0,
                    n_rows,
                    n_rows,
                    estimated_matrix_bytes);
    return out;
}

} // namespace cyxwiz
