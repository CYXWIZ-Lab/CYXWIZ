#pragma once

#include <arrow/api.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

std::string TrimAscii(const std::string& value);
std::string ToLowerAscii(std::string value);

bool ParseIntParam(const std::map<std::string, std::string>& params,
                   const std::string& key,
                   int& out,
                   const std::string& op_name,
                   std::string& error);

bool ParseDoubleParam(const std::map<std::string, std::string>& params,
                      const std::string& key,
                      double& out,
                      const std::string& op_name,
                      std::string& error);

// `rows_note` ends an error about the labels: " (in the Train rows)" when
// `table` is the Train part of a split table, whose whole column may well
// hold what these rows lack.
arrow::Status ReadClassificationLabels(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& target_col,
    const std::string& op_name,
    std::vector<int>& labels,
    std::vector<std::string>& class_labels,
    bool& numeric_labels,
    const std::string& rows_note = {});

// Refuses a prediction column (a class label or a number) whose name the
// input already has: a later step could then read neither by its name. A step
// that fits, loads or saves a model asks before it starts, so a taken name
// costs no fit and overwrites no saved model. The time-to-event steps refuse
// a taken risk column with their other columns (time_to_event_step.h).
arrow::Status CheckPredictionColumn(const arrow::Table& input,
                                    const std::string& prediction_col,
                                    const std::string& op_name);

// Appends the predicted classes as a column marked as model output
// (feature_matrix_utils.h); refuses a column name already in the input.
arrow::Result<std::shared_ptr<arrow::Table>> AppendClassificationPredictions(
    const std::shared_ptr<arrow::Table>& input,
    const std::string& prediction_col,
    const std::vector<std::string>& class_labels,
    bool numeric_labels,
    const std::vector<int>& predicted_classes,
    const std::string& op_name);

// The accuracy of each part of `input` (part_scores.h), one predicted class
// per row in row order: the share of a part's rows with a label whose
// predicted class is that label. "Train accuracy 0.932 (1,050 rows), then
// validation 0.884 (225 rows), then test 0.871 (225 rows)", parted by
// kOutcomeSeparator, or "accuracy 0.932 (1,500 rows)" when no Data Split
// marked the rows. A row with no label is not counted; a part with no
// labelled row is left out.
arrow::Result<std::string> DescribeAccuracyOfEachPart(
    const std::shared_ptr<arrow::Table>& input,
    const std::string& target_col,
    const std::vector<std::string>& class_labels,
    const std::vector<int>& predicted_classes,
    const std::string& op_name);

} // namespace cyxwiz
