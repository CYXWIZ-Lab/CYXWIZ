#pragma once

// Cox Model node (TOFIX269 269.2): the classic Cox proportional hazards model
// (core/cox_model.h, lifelines' CoxPHFitter with a penalizer: L2, and an L1
// share that sets weak coefficients to exactly 0, TOFIX274 274.3) fitted on a
// time column and an event column. It learns from the Train rows when a Data
// Split marked them (every row otherwise) and gives every row its risk, the
// log partial hazard (higher: the event is expected sooner).
//
// Outputs: Predictions (the input plus the risk column), Model (the fitted
// model as a cyxwiz_classic_model artifact, which the Classic Model Predictor
// applies to other rows) and Coefficients (one row per feature: coefficient,
// hazard ratio, standard error, z, p-value). The C-index of the Train rows,
// and of the Validation and Test rows when the split marked them, is the
// node's outcome line and is saved with the model.

#include "classic_model_common.h"

#include "../cox_model.h"

namespace cyxwiz {

class CoxModelOperator : public IPipelineOperator {
public:
    std::string GetName() const override { return "CoxModel"; }
    PipelineBand GetBand() const override { return PipelineBand::DataPrep; }

    bool Configure(const std::map<std::string, std::string>& params, std::string& error) override;
    arrow::Result<std::shared_ptr<arrow::Table>> Apply(const std::shared_ptr<arrow::Table>& input) override;
    // Pin 1 is the Model (a file, not a table); pin 2 the coefficients.
    std::vector<std::shared_ptr<arrow::Table>> ExtraOutputs() const override { return {nullptr, coefficients_}; }
    std::string OutcomeSummary() const override { return outcome_; }

private:
    std::vector<std::string> feature_cols_;  // empty: every number column but the time and the event
    std::string time_col_;
    std::string event_col_;
    std::string prediction_col_ = "risk";
    std::string model_path_;
    CoxFitOptions options_;
    std::shared_ptr<arrow::Table> coefficients_;
    std::string outcome_;
};

}  // namespace cyxwiz
