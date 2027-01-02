#include "cross_validation_folds.h"

#include "datasets/class_order.h"
#include "split_partitioning.h"

#include <cyxwiz/model_evaluation.h>

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

namespace cyxwiz {

std::vector<int> FoldOfRows(const std::vector<char>& out, const std::vector<int>& stratum,
                            const FoldPlanSettings& settings, int repeat, std::string& error) {
    error.clear();
    const auto fail = [&error](std::string why) {
        error = std::move(why);
        return std::vector<int>{};
    };
    if (settings.folds < 2 || settings.folds > 20) return fail("folds must be 2 to 20");
    if (settings.repeats < 1 || repeat < 0 || repeat >= settings.repeats) return fail("the repeat is not one of the plan's");
    if (!(settings.validation_share >= 0.0 && settings.validation_share < 1.0))
        return fail("the validation share must be at least 0 and below 1");
    if (!stratum.empty() && stratum.size() != out.size()) return fail("the strata do not name every row");
    std::vector<size_t> pool;
    pool.reserve(out.size());
    for (size_t row = 0; row < out.size(); ++row)
        if (!out[row]) pool.push_back(row);
    if (pool.size() < static_cast<size_t>(settings.folds) * 2)
        return fail(std::to_string(pool.size()) + " rows are too few for " + std::to_string(settings.folds) + " folds");

    std::vector<int> fold_of_row(out.size(), kFoldOut);
    if (!settings.given_folds.empty()) {
        if (settings.repeats > 1) return fail("given folds cannot be repeated: they are the same in every repeat");
        if (settings.given_folds.size() != pool.size())
            return fail("the given folds name " + std::to_string(settings.given_folds.size()) + " rows; " +
                        std::to_string(pool.size()) + " rows are used");
        for (size_t i = 0; i < pool.size(); ++i) {
            const int f = settings.given_folds[i];
            if (f < 1 || f > settings.folds) return fail("a given fold is not 1 to " + std::to_string(settings.folds));
            fold_of_row[pool[i]] = f - 1;
        }
    } else {
        const unsigned int seed = settings.seed + static_cast<unsigned int>(repeat);
        std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
        if (!stratum.empty()) {
            std::vector<int> labels;
            labels.reserve(pool.size());
            for (const size_t row : pool) labels.push_back(stratum[row]);
            splits = ModelEvaluation::StratifiedKFoldSplit(labels, settings.folds, true, seed);
        } else {
            splits = ModelEvaluation::KFoldSplit(static_cast<int>(pool.size()), settings.folds, true, seed);
        }
        if (splits.size() != static_cast<size_t>(settings.folds)) return fail("the folds could not be drawn");
        for (size_t k = 0; k < splits.size(); ++k)
            for (const int i : splits[k].second) fold_of_row[pool[static_cast<size_t>(i)]] = static_cast<int>(k);
    }
    if (!settings.given_validation.empty()) {
        if (settings.given_folds.empty()) return fail("given validation parts need given folds");
        if (settings.given_validation.size() != static_cast<size_t>(settings.folds))
            return fail("the given validation parts name " + std::to_string(settings.given_validation.size()) + " folds, not " +
                        std::to_string(settings.folds));
        for (size_t k = 0; k < settings.given_validation.size(); ++k)
            for (const int at : settings.given_validation[k])
                if (at < 0 || static_cast<size_t>(at) >= pool.size() || fold_of_row[pool[static_cast<size_t>(at)]] == static_cast<int>(k))
                    return fail("fold " + std::to_string(k + 1) + "'s given validation part names a row that is not one of "
                                "its training rows");
    }
    std::vector<size_t> sizes(static_cast<size_t>(settings.folds), 0);
    for (const int f : fold_of_row)
        if (f >= 0) ++sizes[static_cast<size_t>(f)];
    for (size_t k = 0; k < sizes.size(); ++k)
        if (sizes[k] == 0) return fail("fold " + std::to_string(k + 1) + " has no rows");
    return fold_of_row;
}

std::vector<int8_t> FoldMarks(const std::vector<int>& fold_of_row, const std::vector<int>& stratum,
                              const FoldPlanSettings& settings, int repeat, int fold) {
    std::vector<int8_t> marks(fold_of_row.size(), kFoldOut);
    std::vector<size_t> training;
    training.reserve(fold_of_row.size());
    for (size_t row = 0; row < fold_of_row.size(); ++row) {
        if (fold_of_row[row] < 0) continue;
        if (fold_of_row[row] == fold) {
            marks[row] = kFoldHeldOut;
        } else {
            marks[row] = kFoldTrain;
            training.push_back(row);
        }
    }
    if (settings.validation_share <= 0.0 || training.empty()) return marks;
    if (!settings.given_validation.empty()) {
        // Positions in the pool rows, in row order.
        std::vector<size_t> pool;
        for (size_t row = 0; row < fold_of_row.size(); ++row)
            if (fold_of_row[row] >= 0) pool.push_back(row);
        if (fold >= 0 && static_cast<size_t>(fold) < settings.given_validation.size())
            for (const int at : settings.given_validation[static_cast<size_t>(fold)])
                if (at >= 0 && static_cast<size_t>(at) < pool.size() && marks[pool[static_cast<size_t>(at)]] == kFoldTrain)
                    marks[pool[static_cast<size_t>(at)]] = kFoldValidation;
        return marks;
    }
    // The validation part by the shared split rule: strata numbered in order
    // of first appearance, as the rule takes them.
    std::vector<uint32_t> class_of_row;
    if (!stratum.empty() && stratum.size() == fold_of_row.size()) {
        std::unordered_map<int, uint32_t> ids;
        class_of_row.reserve(training.size());
        for (const size_t row : training)
            class_of_row.push_back(ids.emplace(stratum[row], static_cast<uint32_t>(ids.size())).first->second);
    }
    const float validation = static_cast<float>(settings.validation_share);
    const auto parts = AssignSplitPartitions(training.size(), class_of_row, 1.0f - validation, validation, 0.0f, true,
                                             settings.seed + static_cast<uint32_t>(repeat));
    for (size_t i = 0; i < training.size(); ++i)
        if (parts[i] == 1) marks[training[i]] = kFoldValidation;
    return marks;
}

arrow::Result<std::vector<int>> StrataOfColumn(const std::shared_ptr<arrow::Table>& table, const std::string& column_name) {
    const auto column = table ? table->GetColumnByName(column_name) : nullptr;
    if (!column) return arrow::Status::Invalid("the column '" + column_name + "' is not in the table");
    std::vector<int> strata;
    strata.reserve(static_cast<size_t>(column->length()));
    const auto type = column->type()->id();
    if (arrow::is_integer(type) || arrow::is_floating(type) || type == arrow::Type::BOOL) {
        ARROW_ASSIGN_OR_RAISE(auto cast, arrow::compute::Cast(column, arrow::float64()));
        std::vector<double> values;
        values.reserve(static_cast<size_t>(column->length()));
        for (const auto& chunk : cast.chunked_array()->chunks()) {
            const auto doubles = std::static_pointer_cast<arrow::DoubleArray>(chunk);
            for (int64_t i = 0; i < doubles->length(); ++i)
                values.push_back(doubles->IsNull(i) ? NAN : doubles->Value(i));
        }
        std::map<double, int> ids;
        for (const double v : values)
            if (std::isfinite(v)) ids.emplace(v, 0);
        int next = 0;
        for (auto& [value, id] : ids) id = next++;
        for (const double v : values) strata.push_back(std::isfinite(v) ? ids.at(v) : -1);
        return strata;
    }
    ARROW_ASSIGN_OR_RAISE(auto cast, arrow::compute::Cast(column, arrow::utf8()));
    std::vector<std::string> texts;
    std::vector<char> missing;
    for (const auto& chunk : cast.chunked_array()->chunks()) {
        const auto strings = std::static_pointer_cast<arrow::StringArray>(chunk);
        for (int64_t i = 0; i < strings->length(); ++i) {
            missing.push_back(strings->IsNull(i) ? 1 : 0);
            texts.push_back(strings->IsNull(i) ? std::string() : strings->GetString(i));
        }
    }
    std::vector<std::string> names;
    {
        std::unordered_map<std::string, int> seen;
        for (size_t i = 0; i < texts.size(); ++i)
            if (!missing[i] && seen.emplace(texts[i], 0).second) names.push_back(texts[i]);
    }
    SortClassNames(names);
    std::unordered_map<std::string, int> ids;
    for (size_t i = 0; i < names.size(); ++i) ids.emplace(names[i], static_cast<int>(i));
    for (size_t i = 0; i < texts.size(); ++i) strata.push_back(missing[i] ? -1 : ids.at(texts[i]));
    return strata;
}

arrow::Result<std::vector<char>> EventsOfColumn(const std::shared_ptr<arrow::Table>& table, const std::string& column_name) {
    const auto column = table ? table->GetColumnByName(column_name) : nullptr;
    if (!column) return arrow::Status::Invalid("the event column '" + column_name + "' is not in the prepared table");
    ARROW_ASSIGN_OR_RAISE(auto cast, arrow::compute::Cast(column, arrow::float64()));
    std::vector<char> events;
    events.reserve(static_cast<size_t>(column->length()));
    for (const auto& chunk : cast.chunked_array()->chunks()) {
        const auto doubles = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        for (int64_t i = 0; i < doubles->length(); ++i) events.push_back(!doubles->IsNull(i) && doubles->Value(i) == 1.0 ? 1 : 0);
    }
    return events;
}

SplitPartitionOptions SplitOptionsOf(const TrainingSplitPolicy& policy, const arrow::Table& table,
                                     const std::string& log_context) {
    const auto has = [&table](const std::string& column) {
        return !column.empty() && table.schema()->GetFieldIndex(column) >= 0;
    };
    const std::string stratify_column = !has(policy.stratify_column) && has(policy.stratify_fallback_column)
                                            ? policy.stratify_fallback_column
                                            : policy.stratify_column;
    const std::string& column = stratify_column.empty() ? policy.label_column : stratify_column;
    bool stratify = policy.stratified && has(column);
    if (stratify && policy.shares_by_model) {
        // Nobody chose this column for the split, so one its rule cannot read
        // is no reason to stop a run.
        const bool bins = policy.continuous_target && stratify_column.empty();
        const auto groups = [&]() -> arrow::Result<std::vector<uint32_t>> {
            ARROW_ASSIGN_OR_RAISE(const auto alone, table.SelectColumns({table.schema()->GetFieldIndex(column)}));
            return bins ? QuantileBinIdsOfColumn(alone, column, /*missing_is_group=*/true)
                        : ClassIdsOfColumn(alone, column, /*missing_is_class=*/true);
        }();
        if (!groups.ok()) {
            spdlog::warn("{}: the model's column '{}' has no shares to keep before the data steps ({})", log_context, column,
                         groups.status().message());
            stratify = false;
        }
    }
    // The source's rows, before the data steps: a missing label is a group of
    // its own, so a step after the source can still drop or fill it.
    return SplitPartitionOptions{policy.label_column, policy.train,   policy.val, policy.test,
                                 policy.shuffle,      policy.seed,    stratify,   log_context,
                                 policy.continuous_target, stratify_column, policy.whole_classes,
                                 /*missing_is_group=*/true, policy.group_column};
}

arrow::Result<TableFoldPlan> FoldPlanOfTable(const std::shared_ptr<arrow::Table>& table, const SplitPartitionOptions& split,
                                             const TrainingSplitFold& fold, const std::string& log_context) {
    if (!table) return arrow::Status::Invalid(log_context + ": no table to mark");
    ARROW_ASSIGN_OR_RAISE(auto split_marked, AddSplitPartitionColumn(table, split));
    const std::vector<int8_t> split_parts = PartitionValues(split_marked);
    std::vector<char> out(split_parts.size(), 0);
    for (size_t row = 0; row < split_parts.size(); ++row) out[row] = split_parts[row] == 2 ? 1 : 0;
    std::vector<int> strata;
    if (!fold.stratify_column.empty()) {
        if (table->schema()->GetFieldIndex(fold.stratify_column) >= 0) {
            ARROW_ASSIGN_OR_RAISE(strata, StrataOfColumn(table, fold.stratify_column));
        } else {
            spdlog::warn("{}: '{}' is not in the table: the folds are not stratified", log_context, fold.stratify_column);
        }
    }
    TableFoldPlan plan;
    // The validation part's strata: the folds' unless another column is named.
    plan.validation_strata = strata;
    if (!fold.validation_stratify_column.empty() && fold.validation_stratify_column != fold.stratify_column) {
        plan.validation_strata.clear();
        if (table->schema()->GetFieldIndex(fold.validation_stratify_column) >= 0) {
            ARROW_ASSIGN_OR_RAISE(plan.validation_strata, StrataOfColumn(table, fold.validation_stratify_column));
        } else {
            spdlog::warn("{}: '{}' is not in the table: the validation part is not stratified", log_context,
                         fold.validation_stratify_column);
        }
    }
    plan.settings.folds = fold.folds;
    plan.settings.repeats = fold.repeat + 1;
    plan.settings.seed = fold.seed;
    plan.settings.validation_share = fold.validation_share;
    plan.settings.given_folds = fold.given_folds;
    plan.settings.given_validation = fold.given_validation;
    std::string error;
    plan.fold_of_row = FoldOfRows(out, strata, plan.settings, fold.repeat, error);
    if (plan.fold_of_row.empty()) return arrow::Status::Invalid("cross-validation: " + error);
    return plan;
}

arrow::Result<std::shared_ptr<arrow::Table>> MarkFoldRows(const std::shared_ptr<arrow::Table>& table,
                                                         const SplitPartitionOptions& split, const TrainingSplitFold& fold,
                                                         const std::string& log_context) {
    ARROW_ASSIGN_OR_RAISE(const TableFoldPlan plan, FoldPlanOfTable(table, split, fold, log_context));
    const std::vector<int8_t> marks = FoldMarks(plan.fold_of_row, plan.validation_strata, plan.settings, fold.repeat, fold.fold);

    arrow::BooleanBuilder keep;
    ARROW_RETURN_NOT_OK(keep.Reserve(static_cast<int64_t>(marks.size())));
    std::vector<int8_t> kept;
    kept.reserve(marks.size());
    size_t counts[3] = {0, 0, 0};
    for (const int8_t mark : marks) {
        keep.UnsafeAppend(mark != kFoldOut);
        if (mark == kFoldOut) continue;
        kept.push_back(mark);
        ++counts[static_cast<size_t>(mark)];
    }
    std::shared_ptr<arrow::Array> mask;
    ARROW_RETURN_NOT_OK(keep.Finish(&mask));
    ARROW_ASSIGN_OR_RAISE(auto filtered, arrow::compute::Filter(table, mask));
    spdlog::info("{}: cross-validation fold {} of {} (repeat {}): {} training / {} validation / {} held-out rows, "
                 "{} test rows left out",
                 log_context, fold.fold + 1, fold.folds, fold.repeat + 1, counts[0], counts[1], counts[2],
                 marks.size() - kept.size());
    return split_partition_detail::AppendPartitionColumn(filtered.table(), kept);
}

arrow::Result<std::shared_ptr<arrow::Table>> JoinValidationToTrain(const std::shared_ptr<arrow::Table>& table) {
    std::vector<int8_t> marks = PartitionValues(table);
    if (std::find(marks.begin(), marks.end(), kFoldValidation) == marks.end()) return table;
    std::replace(marks.begin(), marks.end(), kFoldValidation, kFoldTrain);
    return split_partition_detail::AppendPartitionColumn(table, marks);
}

}  // namespace cyxwiz
