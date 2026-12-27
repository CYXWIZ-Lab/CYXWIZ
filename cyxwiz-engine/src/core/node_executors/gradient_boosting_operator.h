#pragma once

#include "gradient_boosting_trainer.h"
#include "pipeline_operator.h"

#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class GradientBoostingClassifierOperator : public IPipelineOperator {
public:
    std::string GetName() const override { return "GradientBoostingClassifier"; }
    PipelineBand GetBand() const override { return PipelineBand::DataPrep; }

    bool Configure(const std::map<std::string, std::string>& params,
                   std::string& error) override;

    // Fits on the Train rows when a Data Split marked them (every row
    // otherwise) and predicts every row, in input order: the class with the
    // objective classes, a float64 number with the objective numbers, a
    // float64 risk (higher = the event is expected sooner) with the objective
    // time_to_event, whose checks and words are the Cox Model's
    // (time_to_event_step.h).
    arrow::Result<std::shared_ptr<arrow::Table>> Apply(
        const std::shared_ptr<arrow::Table>& input) override;

    // "Train accuracy 0.932 (1,050 rows), validation ..., test ..., 100
    // rounds" (classes), "Train RMSE 0.412 (1,050 rows), ..." (numbers) or
    // "Train C-index 0.712 (1,050 rows), ..." (time to event), the parts
    // joined by a middle dot, from the last Apply (part_scores.h).
    std::string OutcomeSummary() const override { return outcome_; }

    void SetProgressCallback(PipelineOperatorProgressCallback callback) override {
        progress_callback_ = std::move(callback);
    }

private:
    std::vector<std::string> feature_cols_;
    std::string target_col_;  // the time with the objective time_to_event
    std::string event_col_;   // read with the objective time_to_event only
    std::string prediction_col_ = "prediction";
    std::string model_path_;
    GradientBoostingObjective objective_ = GradientBoostingObjective::Classes;
    GradientBoostingTrainingOptions options_;
    PipelineOperatorProgressCallback progress_callback_;
    std::string outcome_;
};

} // namespace cyxwiz
