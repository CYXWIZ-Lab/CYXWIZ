#pragma once

#include "decision_tree_model.h"
#include "decision_tree_trainer.h"
#include "pipeline_operator.h"

#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class DecisionTreeClassifierOperator : public IPipelineOperator {
public:
    std::string GetName() const override { return "DecisionTreeClassifier"; }
    PipelineBand GetBand() const override { return PipelineBand::DataPrep; }

    bool Configure(const std::map<std::string, std::string>& params,
                   std::string& error) override;

    // Fits on the Train rows when a Data Split marked them (every row
    // otherwise) and predicts every row, in input order.
    arrow::Result<std::shared_ptr<arrow::Table>> Apply(
        const std::shared_ptr<arrow::Table>& input) override;

    // "Train accuracy 0.932 (1,050 rows), validation ..., test ..., 15
    // nodes, depth 4" from the last Apply (part_scores.h).
    std::string OutcomeSummary() const override { return outcome_; }

    void SetProgressCallback(PipelineOperatorProgressCallback callback) override {
        progress_callback_ = std::move(callback);
    }

private:
    std::vector<std::string> feature_cols_;
    std::string target_col_;
    std::string prediction_col_ = "prediction";
    std::string model_path_;
    DecisionTreeTrainingOptions options_;
    PipelineOperatorProgressCallback progress_callback_;
    std::string outcome_;
};

} // namespace cyxwiz
