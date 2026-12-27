#include "gradient_boosting_operator.h"
#include "../explore_presentation.h"
#include "../profiler_trace.h"
#include "../split_partitioning.h"
#include "dense_feature_memory_preflight.h"
#include "feature_matrix_utils.h"
#include "part_scores.h"
#include "tree_classification_utils.h"
#include "tree_model_artifact.h"

#include <spdlog/spdlog.h>

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

bool GradientBoostingClassifierOperator::Configure(
    const std::map<std::string, std::string>& params,
    std::string& error) {
    feature_cols_.clear();
    target_col_.clear();
    prediction_col_ = "prediction";
    model_path_.clear();
    options_ = GradientBoostingTrainingOptions{};

    auto fc = params.find("feature_cols");
    if (fc != params.end()) {
        ParseCommaList(fc->second, feature_cols_);
    }

    auto target = params.find("target_col");
    if (target == params.end() || TrimAscii(target->second).empty()) {
        error = "GradientBoostingClassifier: 'target_col' parameter is required";
        return false;
    }
    target_col_ = TrimAscii(target->second);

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
                       options_.min_samples_leaf, GetName(), error)) {
        return false;
    }

    if (options_.n_estimators < 1) {
        error = "GradientBoostingClassifier: n_estimators must be >= 1";
        return false;
    }
    if (options_.learning_rate <= 0.0) {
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
    std::vector<std::string> resolved_features;
    ARROW_RETURN_NOT_OK(ResolveFeatureColumns(
        input, feature_cols_, target_col_, GetName(), resolved_features));

    // The rows it learns from: the Train rows when a Data Split marked them
    // (every row otherwise), of the columns it reads. It predicts every row.
    std::vector<std::string> fit_columns = resolved_features;
    fit_columns.push_back(target_col_);
    ARROW_ASSIGN_OR_RAISE(auto train, TrainRowsOf(input, fit_columns));
    const bool split = input->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    if (split && train->num_rows() == 0) {
        return arrow::Status::Invalid(
            "GradientBoostingClassifier: the Train rows are empty");
    }

    // Besides the labels, scores and predictions: the tree learner keeps each feature's row order for
    // the whole fit and a working copy per tree (32-bit row indexes, so the two together are one
    // 8-byte column per feature), and its gradients and second derivatives.
    const uint64_t model_workspace_columns =
        static_cast<uint64_t>(options_.n_estimators) + 3ULL +
        static_cast<uint64_t>(resolved_features.size()) + 2ULL;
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

    report_progress("Reading labels",
                    "Reading GradientBoosting target labels",
                    0.40,
                    0,
                    static_cast<uint64_t>(n_samples),
                    estimated_matrix_bytes);
    std::vector<int> labels;
    std::vector<std::string> class_labels;
    bool numeric_labels = false;
    ARROW_RETURN_NOT_OK(ReadClassificationLabels(
        train, target_col_, GetName(), labels, class_labels, numeric_labels,
        split ? " (in the Train rows)" : ""));
    // The fit holds its matrix and its labels: the copy of the Train rows goes.
    train.reset();
    if (labels.size() != static_cast<size_t>(n_samples)) {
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
        model = trainer.Fit(features, labels, class_labels.size(),
                            resolved_features, class_labels, numeric_labels);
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
    std::vector<int> predictions;
    if (!split) {
        predictions = model.PredictClasses(features);
    } else {
        std::vector<std::vector<double>>().swap(features);
        ARROW_ASSIGN_OR_RAISE(predictions, PredictInSlices<int>(
            input, resolved_features, GetName(), n_samples,
            [&model](const std::vector<std::vector<double>>& rows) {
                return model.PredictClasses(rows);
            },
            GetCancellationQuery()));
    }
    ARROW_ASSIGN_OR_RAISE(std::string accuracy, DescribeAccuracyOfEachPart(
        input, target_col_, model.ClassLabels(), predictions, GetName()));
    AppendOutcomePart(accuracy,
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
        "GradientBoostingClassifier: fit {} {}rows x {} features, classes={}, "
        "estimators={}, max_depth={}, learning_rate={}; predicted {} rows",
        n_samples,
        split ? "Train " : "",
        resolved_features.size(),
        class_labels.size(),
        model.Trees().size(),
        model.MaxDepth(),
        options_.learning_rate,
        n_rows);

    report_progress("Appending predictions",
                    "Appending GradientBoosting predictions",
                    0.95,
                    n_rows,
                    n_rows,
                    estimated_matrix_bytes);
    ARROW_ASSIGN_OR_RAISE(auto out, AppendClassificationPredictions(
        input,
        prediction_col_,
        model.ClassLabels(),
        model.HasNumericLabels(),
        predictions,
        GetName()));
    outcome_ = std::move(accuracy);
    report_progress("Complete",
                    "GradientBoostingClassifier materialization complete",
                    1.0,
                    n_rows,
                    n_rows,
                    estimated_matrix_bytes);
    return out;
}

} // namespace cyxwiz
