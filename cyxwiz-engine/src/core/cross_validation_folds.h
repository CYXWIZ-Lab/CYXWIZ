#pragma once

// The fold plan of a cross-validation (TOFIX272 272.1): for each training of
// a k-fold run, which source rows it trains on, which it validates on and
// which it scores. One rule serves the pipeline run's marks (the data steps
// before the Data Split then learn from the fold's training rows only,
// training_split_policy.h) and a prepared table in memory
// (cross_validation_runner.h).
//
// The rows are the training input's source rows. The graph's own test rows
// (found by the shared split rule, as the pipeline run finds them) are in no
// part. The other rows, the pool, are cut into k folds; each fold is held out
// once, the other folds' rows train. A validation share above 0 carves a
// validation part (the rows that pick the best epoch) from those training
// rows by the shared split rule (AssignSplitPartitions).

#include "training_split_policy.h"

#include <arrow/result.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {

// A source row's mark in one training: its "__partition__" value, or out.
inline constexpr int8_t kFoldOut = -1;  // the graph's own test rows: in no part
inline constexpr int8_t kFoldTrain = 0;
inline constexpr int8_t kFoldValidation = 1;
inline constexpr int8_t kFoldHeldOut = 2;

struct FoldPlanSettings {
    int folds = 5;                  // 2 .. 20
    int repeats = 1;                // each repeat draws its folds again (seed + repeat)
    uint32_t seed = 42;
    double validation_share = 0.0;  // of a fold's training rows; 0: no validation part
    // Given folds (1 .. folds per pool row, in row order) instead of drawn
    // ones; one repeat only.
    std::vector<int> given_folds;
    // With given folds and a validation share: each fold's validation part,
    // as positions (0-based) in the pool rows, instead of drawn (a test's
    // fixed parts). Empty: drawn.
    std::vector<std::vector<int>> given_validation;
};

// Each row's fold (0-based) in repeat `repeat` (0-based), kFoldOut for the
// rows `out` names (the graph's test rows). `stratum` gives each row's
// stratum (a class, an event: any whole number; empty for unstratified
// folds): the folds then keep each stratum's share
// (ModelEvaluation::StratifiedKFoldSplit, else KFoldSplit, both shuffled
// with seed + repeat). Empty with `error` when the plan cannot be made (too
// few rows, bad given folds, bad settings).
std::vector<int> FoldOfRows(const std::vector<char>& out, const std::vector<int>& stratum,
                            const FoldPlanSettings& settings, int repeat, std::string& error);

// The marks of fold `fold` (0-based) of a repeat, from that repeat's
// FoldOfRows: its rows kFoldHeldOut, the other folds' rows kFoldTrain, or
// kFoldValidation for the validation part (the shared split rule over those
// rows in row order, by `stratum`, with the validation share and seed +
// repeat; or the given part), the out rows kFoldOut. `stratum` is the
// validation part's (the folds' own, or a time-to-event graph's events when
// its folds are not stratified); empty: not stratified.
std::vector<int8_t> FoldMarks(const std::vector<int>& fold_of_row, const std::vector<int>& stratum,
                              const FoldPlanSettings& settings, int repeat, int fold);

// Each row's stratum from a column: its classes numbered in sorted order
// (numbers by value; text in class-name order, as the label policy numbers
// classes), so the folds come out as when the column holds those numbers.
// A missing value is -1.
arrow::Result<std::vector<int>> StrataOfColumn(const std::shared_ptr<arrow::Table>& table, const std::string& column);

// Each row's event (1) or not (0, or missing), from a time-to-event graph's
// event column.
arrow::Result<std::vector<char>> EventsOfColumn(const std::shared_ptr<arrow::Table>& table, const std::string& column);

struct SplitPartitionOptions;

// The shared split rule's options for a table under the graph's policy, as
// the pipeline run marks the table's rows: stratified by the policy's column
// (a time-to-event graph's event column, else the label) only when the table
// has it; by its fallback (stratify_fallback_column) when the table has only
// that; and not by a column only the model step names (shares_by_model) that
// the rule cannot read.
SplitPartitionOptions SplitOptionsOf(const TrainingSplitPolicy& policy, const arrow::Table& table,
                                     const std::string& log_context);

// A table's fold plan under a fold block, as MarkFoldRows makes it: each
// row's fold in the block's repeat (kFoldOut for the rows `split` puts in
// Test), and the validation part's strata (FoldMarks' `stratum`).
struct TableFoldPlan {
    FoldPlanSettings settings;
    std::vector<int> fold_of_row;
    std::vector<int> validation_strata;
};
arrow::Result<TableFoldPlan> FoldPlanOfTable(const std::shared_ptr<arrow::Table>& table, const SplitPartitionOptions& split,
                                             const TrainingSplitFold& fold, const std::string& log_context);

// A training input's source rows marked for one fold (the pipeline run's
// marks with a TrainingSplitFold): the rows `split` puts in Test are left
// out, the others carry the fold's marks in "__partition__" (replacing any).
// The folds stratified by `fold.stratify_column` and the validation part by
// `fold.validation_stratify_column` when the table has them (otherwise
// unstratified, with a warning naming `log_context`).
arrow::Result<std::shared_ptr<arrow::Table>> MarkFoldRows(const std::shared_ptr<arrow::Table>& table,
                                                         const SplitPartitionOptions& split, const TrainingSplitFold& fold,
                                                         const std::string& log_context);

// Train on all rows after a cross-validation (TOFIX272 272.4): a marked
// table's validation rows (1) marked Train (0) with its training rows, so
// the pool the folds used trains together; its test rows (2) keep their
// mark. An unmarked table, or one with no validation row, comes back as it is.
arrow::Result<std::shared_ptr<arrow::Table>> JoinValidationToTrain(const std::shared_ptr<arrow::Table>& table);

}  // namespace cyxwiz
