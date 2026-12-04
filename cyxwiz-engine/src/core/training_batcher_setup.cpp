#include "training_batcher_setup.h"
#include "training_executor.h"

#include "arrow_dataset.h"
#include "data_budget.h"
#include "label_column_resolver.h"
#include "label_vocabulary.h"
#include "classification_decision.h"
#include "prefetch_batcher.h"
#include "split_partitioning.h"
#include "worker_defaults.h"
#include "node_executors/text_column_utils.h"

#include <spdlog/spdlog.h>

#include <arrow/array.h>
#include <arrow/table.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <numeric>
#include <vector>

namespace cyxwiz {

namespace {

void ApplyPrefetchWrappers(TrainingBatcherSet& result,
                           const TrainingConfiguration& config,
                           const char* dataset_kind) {
    if (config.prefetch_factor <= 0) {
        return;
    }

    const size_t queue_depth = static_cast<size_t>(config.prefetch_factor);
    if (result.train) {
        result.prefetch_train = std::make_unique<PrefetchBatcher>(
            *result.train, queue_depth, std::string(dataset_kind) + " train");
        result.train = result.prefetch_train.get();
    }
    if (result.val) {
        result.prefetch_val = std::make_unique<PrefetchBatcher>(
            *result.val, queue_depth, std::string(dataset_kind) + " validation");
        result.val = result.prefetch_val.get();
    }
    if (result.test) {
        result.prefetch_test = std::make_unique<PrefetchBatcher>(
            *result.test, queue_depth, std::string(dataset_kind) + " test");
        result.test = result.prefetch_test.get();
    }

    spdlog::info("TrainingExecutor: enabled {} async batch prefetch "
                 "(prefetch_factor={}, train={}, val={}, test={})",
                 dataset_kind,
                 config.prefetch_factor,
                 result.prefetch_train ? "yes" : "no",
                 result.prefetch_val ? "yes" : "no",
                 result.prefetch_test ? "yes" : "no");
}

std::string LowerAscii(std::string value) {
    for (char& c : value) {
        c = static_cast<char>(
            std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

std::string TrimAscii(const std::string& value) {
    const auto begin = std::find_if_not(
        value.begin(), value.end(),
        [](unsigned char c) { return std::isspace(c) != 0; });
    const auto end = std::find_if_not(
        value.rbegin(), value.rend(),
        [](unsigned char c) { return std::isspace(c) != 0; }).base();
    return begin < end ? std::string(begin, end) : std::string{};
}

bool RequiresClassIndexTargets(const TrainingConfiguration& config) {
    // The Pair / Triplet Dataset Builder groups rows by their class id.
    if (config.metric_sampling != MetricSampling::None) return true;
    if (!UsesClassIndexTargets(config.loss_type) ||
        config.preprocessing.has_onehot) {
        return false;
    }
    const auto weights = config.loss_params.find("class_weights");
    const bool has_weights = weights != config.loss_params.end() &&
                             !TrimAscii(weights->second).empty();
    // Balanced weights come from the run's label policy, so the request
    // itself picks class-index targets: a weighted loss over them is
    // PyTorch's weighted mean (sum w_y l / sum w_y), over one-hot rows it is a
    // plain mean.
    return has_weights || IsBalancedClassWeightRequest(config) || config.loss_params.contains("ignore_index");
}

// The target form and normalization of one role's batcher: the split's train,
// validation and test batchers and a supplied Validation / Test table all come
// through here, so every role reads labels the way Train does (TOFIX223 0.5:
// supplied roles once tested is_time_series instead of the continuous target,
// so a regression graph's supplied roles got one-hot class labels).
template <typename BatcherT>
void ApplyRoleTargetTransform(const TrainingConfiguration& config, const std::string& label_column,
                              BatcherT& batcher) {
    const bool continuous_target = UsesContinuousTargetMetrics(config);
    if (continuous_target) batcher.SetRegressionTargetWidth(RegressionTargetWidth(config), label_column);
    if (config.preprocessing.has_normalization) {
        batcher.SetNormalization(config.preprocessing.norm_mean, config.preprocessing.norm_std);
    }
    if (continuous_target || UsesScalarBinaryTargets(config.loss_type)) {
        batcher.SetScalarLabelMode(true);
    } else if (RequiresClassIndexTargets(config)) {
        batcher.SetClassIndexLabelMode(true);
    } else if (config.preprocessing.has_onehot) {
        batcher.SetOneHotEncoding(config.preprocessing.num_classes);
    } else {
        batcher.SetOneHotEncoding(config.output_size);
    }
}

// The split of every table that is not a time series: the shared split rule
// (split_partitioning.h, TOFIX178 S0-g1) marks each row's partition over the
// run's three shares, with or without a Data Split (without one: the default
// shares, shuffled). The split's own Shuffle (SplitPolicy::shuffle, the Data
// Split's setting) decides between a seeded draw, like scikit-learn's
// train_test_split, and contiguous slices in file order with the rule's
// largest-remainder counts; stratified, each class by itself. The Data
// Loader's shuffle orders the batches and has no say in the split (it once
// had: with it off, or without a Data Split, validation was the last rows of
// the file, one class of a file sorted by class; TRN-11). A time series is cut
// in time order by its own split's marks.
SplitPartitionOptions SharedSplitOptions(const TrainingConfiguration& config, const std::string& label_column,
                                         const char* log_context) {
    return SplitPartitionOptions{label_column,
                                 config.train_ratio,
                                 config.val_ratio,
                                 config.test_ratio,
                                 config.dataset_roles.policy.shuffle,
                                 static_cast<uint32_t>(std::max(0, config.split_seed)),
                                 config.stratified,
                                 log_context};
}

// A binary loss reads a number label as its target (0 / 1, or a
// probability): only a text label needs the policy's classes.
bool NeedsLabelPolicy(LabelMode mode, const arrow::DataType& type) {
    return mode == LabelMode::ClassIndex || (mode == LabelMode::Binary && IsTextLabelType(type));
}

void LogLabelPolicy(const LabelPolicy& policy) {
    if (policy.classes.empty()) {
        spdlog::info("TrainingExecutor: label column '{}' holds class numbers, kept as they are", policy.column);
    } else {
        std::string names;
        for (size_t c = 0; c < policy.classes.size() && c < 8; ++c)
            names += (c ? ", " : "") + policy.classes[c];
        spdlog::info("TrainingExecutor: label column '{}': {} classes from the Train rows, numbered {}: {}{}",
                     policy.column, policy.classes.size(),
                     policy.text_classes.empty() ? "in number order" : "in sorted order", names,
                     policy.classes.size() > 8 ? ", ..." : "");
    }
    for (const auto& warning : policy.warnings) spdlog::warn("TrainingExecutor: {}", warning);
}

// class_weight=balanced from the policy's Train counts: n / (K x n_c) for
// each of the K class outputs (scikit-learn's "balanced"). Throws when a
// class has no Train rows (its weight would be infinite) or the outputs are
// not classes.
std::vector<float> BalancedClassWeights(const LabelPolicy& policy) {
    const auto refuse = [](const std::string& why) {
        throw std::runtime_error("class_weight=balanced cannot be computed: " + why +
                                 ". Set the loss's class weight to none, or give manual weights.");
    };
    if (policy.mode != LabelMode::ClassIndex || policy.num_classes == 0)
        refuse("the model's outputs are not classes (pair or triplet class ids only group rows)");
    const size_t classes = policy.num_classes;
    const auto name_of = [&policy](size_t c) {
        return c < policy.classes.size() ? "'" + policy.classes[c] + "'" : std::to_string(c);
    };
    uint64_t total = 0;
    std::string missing;
    size_t missing_count = 0;
    for (size_t c = 0; c < classes; ++c) {
        const uint64_t rows = c < policy.train_counts.size() ? policy.train_counts[c] : 0;
        total += rows;
        if (rows == 0 && missing_count++ < 5) missing += (missing.empty() ? "" : ", ") + name_of(c);
    }
    if (missing_count > 0)
        refuse("the Train part has no rows of class " + missing + (missing_count > 5 ? " and others" : "") +
               ", so its weight would be infinite");
    std::vector<float> weights(classes);
    std::string counts, shown;
    for (size_t c = 0; c < classes; ++c) {
        weights[c] = static_cast<float>(static_cast<double>(total) /
                                        (static_cast<double>(classes) * static_cast<double>(policy.train_counts[c])));
        counts += (c ? ", " : "") + name_of(c) + ":" + std::to_string(policy.train_counts[c]);
        shown += fmt::format("{}{:.8g}", c ? ", " : "", weights[c]);
    }
    spdlog::info("TrainingExecutor: balanced CrossEntropy class weights from the Train part's counts [{}] -> [{}]",
                 counts, shown);
    return weights;
}

// The run's label policy over a file's label column, a row group at a time:
// the rows of `split`'s Train bucket (every row without a split) make it,
// its Validation and Test buckets are checked against it.
std::shared_ptr<const LabelPolicy> ParquetLabelPolicy(const TrainingConfiguration& config,
                                                      const ParquetBackedDataset& dataset,
                                                      const std::string& label_column,
                                                      const ParquetRowSplit* split) {
    const LabelMode mode = RunLabelMode(config);
    const auto schema = dataset.GetSchema();
    const int position = schema && !label_column.empty() ? schema->GetFieldIndex(label_column) : -1;
    if (mode == LabelMode::None || position < 0 || !NeedsLabelPolicy(mode, *schema->field(position)->type()))
        return nullptr;
    LabelPass pass(mode, label_column, RunClassOutputs(config));
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g) {
        const auto column = dataset.ReadRowGroupColumn(g, label_column);
        if (!column) throw std::runtime_error("label column '" + label_column + "' could not be read");
        const int8_t* parts = nullptr;
        if (split) {
            const size_t offset = static_cast<size_t>(split->group_offset[static_cast<size_t>(g)]);
            if (offset + static_cast<size_t>(column->length()) > split->bucket.size())
                throw std::runtime_error("the row split does not cover the label column '" + label_column + "'");
            parts = reinterpret_cast<const int8_t*>(split->bucket.data() + offset);
        }
        pass.Add(*column, parts);
    }
    return RunLabelPolicy(config, pass);
}

// A supplied Validation / Test table's label column against the Train rows'
// classes (owner Q14): its own column name, every row in `part`.
void CheckSuppliedRoleLabels(const LabelPolicy& policy, const std::shared_ptr<ArrowDataset>& arrow,
                             const std::shared_ptr<ParquetBackedDataset>& parquet, const std::string& label_column,
                             int8_t part) {
    LabelPass pass(policy.mode, label_column, policy.num_classes);
    if (arrow && arrow->GetArrowTable()) {
        const auto column = arrow->GetArrowTable()->GetColumnByName(label_column);
        if (!column) return;  // the batcher refuses a missing label column, naming it
        for (const auto& chunk : column->chunks()) pass.Add(*chunk, part);
    } else if (parquet) {
        const auto schema = parquet->GetSchema();
        if (!schema || schema->GetFieldIndex(label_column) < 0) return;
        for (int g = 0; g < parquet->GetNumRowGroups(); ++g) {
            const auto column = parquet->ReadRowGroupColumn(g, label_column);
            if (!column) throw std::runtime_error("label column '" + label_column + "' could not be read");
            for (const auto& chunk : column->chunks()) pass.Add(*chunk, part);
        }
    }
    for (const auto& warning : pass.CheckAgainst(policy)) spdlog::warn("TrainingExecutor: {}", warning);
}

} // namespace

void AttachTrainingBatcherPrefetchWrappers(
    TrainingBatcherSet& batchers,
    const TrainingConfiguration& config,
    const char* dataset_kind) {
    ApplyPrefetchWrappers(batchers, config, dataset_kind);
}

TrainingInputSizeResolution ResolveTabularTrainingInputSize(
    const TrainingConfiguration& config,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& label_column) {

    if (config.is_time_series) {
        return {config.input_size, true, true};
    }
    // No label named: every numeric column is an input. A label the table
    // lacks is not counted as an input in its place: the caller refuses the
    // run (`label_column_missing`).
    const int label_index = schema && !label_column.empty() ? schema->GetFieldIndex(label_column) : -1;
    TrainingInputSizeResolution resolution;
    resolution.input_size = CountNumericBatchFeatureColumns(schema, label_index, {}, config.excluded_feature_columns);
    resolution.has_separate_label_column = label_index >= 0;
    resolution.label_column_missing = !label_column.empty() && label_index < 0;
    return resolution;
}

bool IsBalancedClassWeightRequest(const TrainingConfiguration& config) {
    if (config.loss_type != gui::NodeType::CrossEntropyLoss) return false;
    const auto it = config.loss_params.find("class_weight");
    return it != config.loss_params.end() && LowerAscii(TrimAscii(it->second)) == "balanced";
}

size_t RunClassOutputs(const TrainingConfiguration& config) {
    if (config.metric_sampling != MetricSampling::None) return 0;
    if (config.preprocessing.has_onehot && config.preprocessing.num_classes > 0) return config.preprocessing.num_classes;
    return config.output_size;
}

LabelMode RunLabelMode(const TrainingConfiguration& config) {
    // Unresolved: the objective needs a target and the graph named no
    // column, so the label is the column the caller names (a run made in
    // code; the Engine's compile refuses such a graph).
    if (!config.target.required_by_objective ||
        (config.target.origin != TargetOrigin::DatasetColumn && config.target.origin != TargetOrigin::Unresolved))
        return LabelMode::None;
    if (config.is_time_series || config.sequence_batch.enabled || UsesContinuousTargetMetrics(config))
        return LabelMode::None;
    if (config.metric_sampling == MetricSampling::None && UsesScalarBinaryTargets(config.loss_type))
        return LabelMode::Binary;
    return LabelMode::ClassIndex;
}

std::shared_ptr<const LabelPolicy> TableLabelPolicy(const TrainingConfiguration& config,
                                                    const std::shared_ptr<arrow::Table>& table,
                                                    const std::string& label_column,
                                                    const std::vector<int8_t>& parts) {
    const LabelMode mode = RunLabelMode(config);
    const auto column = table && !label_column.empty() ? table->GetColumnByName(label_column) : nullptr;
    if (mode == LabelMode::None || !column || !NeedsLabelPolicy(mode, *column->type())) return nullptr;
    if (!parts.empty() && parts.size() != static_cast<size_t>(column->length()))
        throw std::runtime_error("the row parts do not cover the label column '" + label_column + "'");
    LabelPass pass(mode, label_column, RunClassOutputs(config));
    pass.Add(*column, parts.empty() ? nullptr : parts.data());
    return RunLabelPolicy(config, pass);
}

std::shared_ptr<const LabelPolicy> RunLabelPolicy(const TrainingConfiguration& config, const LabelPass& pass) {
    auto policy = pass.Finish();
    if (IsBalancedClassWeightRequest(config)) policy->class_weights = BalancedClassWeights(*policy);
    LogLabelPolicy(*policy);
    return policy;
}

std::shared_ptr<const LabelPolicy> ItemLabelPolicy(const TrainingConfiguration& config,
                                                   const std::vector<int>& train_classes) {
    // The classes come from the dataset's structure (folders, a CSV's class
    // column), read by a class loss.
    if (!config.target.required_by_objective || config.target.origin != TargetOrigin::DatasetStructure ||
        config.is_time_series || config.sequence_batch.enabled || UsesContinuousTargetMetrics(config) ||
        UsesScalarBinaryTargets(config.loss_type) || config.metric_sampling != MetricSampling::None)
        return nullptr;
    const size_t outputs = RunClassOutputs(config);
    if (outputs == 0) return nullptr;
    auto policy = std::make_shared<LabelPolicy>();
    policy->mode = LabelMode::ClassIndex;
    policy->num_classes = outputs;
    policy->train_counts.assign(outputs, 0);
    for (const int c : train_classes) {
        if (c < 0) ++policy->train_missing;
        else if (static_cast<size_t>(c) < outputs) ++policy->train_counts[static_cast<size_t>(c)];
    }
    if (IsBalancedClassWeightRequest(config)) policy->class_weights = BalancedClassWeights(*policy);
    return policy;
}

TrainingBatcherSet BuildArrowTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ArrowDataset> dataset,
    const std::string& label_column,
    int batch_size) {

    TrainingBatcherSet result;
    const std::string class_label =
        !config.target.primary_column.empty() ? config.target.primary_column : label_column;
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    if (num_workers != config.num_workers) {
        spdlog::warn("TrainingExecutor: clamping Arrow num_workers from {} to {} based on platform",
                     config.num_workers, num_workers);
    }

    spdlog::info("TrainingExecutor: Using Arrow dataset for training "
                 "(batch_size={}, shuffle={}, split_shuffle={}, train_ratio={:.2f}, time_series={}, num_workers={}, "
                 "prefetch_factor={}, seed={})",
                 batch_size, config.shuffle, config.dataset_roles.policy.shuffle, config.train_ratio,
                 config.is_time_series, num_workers, config.prefetch_factor,
                 config.dataloader_seed);

    const bool continuous_target = UsesContinuousTargetMetrics(config);
    const std::string effective_label =
        !config.target.primary_column.empty()
            ? config.target.primary_column
            : (config.is_time_series ? "y" : label_column);

    // Every batcher reads its rows by their partition. A table the pipeline
    // run marked (TOFIX178 S0-g2) keeps its partition: the steps learned from
    // those Train rows. A time series is marked by its own split. Every other
    // table is marked here by the shared split rule; a split that cannot be
    // made stops the build with the reason (it once went on with slices in
    // file order, so a stratified, shuffled request trained unstratified and
    // unshuffled; TRN-12).
    const bool marked = dataset && dataset->GetArrowTable() &&
        dataset->GetArrowTable()->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    const std::string partition_col = kSplitPartitionColumn;
    auto effective_dataset = dataset;
    if (!marked && !config.is_time_series) {
        auto partitioned = AddSplitPartitionColumn(
            dataset ? dataset->GetArrowTable() : nullptr,
            SharedSplitOptions(config, label_column, "TrainingExecutor Arrow"));
        if (!partitioned.ok()) {
            throw std::runtime_error("the training, validation and test split could not be prepared: " +
                                     partitioned.status().message());
        }
        effective_dataset = std::make_shared<ArrowDataset>(
            partitioned.ValueOrDie(), dataset->GetName() + "_split");
    }
    // The partition decides each batcher's rows; the batchers' own ratio
    // slices are not used (validation share 0).
    constexpr float kNoRatioSlices = 0.0f;

    // The run's label policy from the Train rows (partition 0), the
    // Validation and Test rows checked against it, before any batcher reads
    // a label: every batcher reads its label cells through it, so no table
    // is re-encoded. Without one (a run that reads no class label) the rows
    // are read as before.
    if (effective_dataset && !config.is_time_series) {
        const auto table = effective_dataset->GetArrowTable();
        result.label_policy = TableLabelPolicy(config, table, effective_label, PartitionValues(table));
    }
    if (dataset && !config.is_time_series && !continuous_target) {
        if (result.label_policy && !result.label_policy->classes.empty()) {
            result.label_classes = result.label_policy->classes;
        } else if (const auto table = dataset->GetArrowTable()) {
            // Class numbers from a Text Tokenizer carry their names.
            if (const auto field = table->schema()->GetFieldByName(class_label))
                result.label_classes = ClassNamesOfField(*field);
        }
    }

    result.arrow_train = std::make_unique<ArrowDatasetBatcher>(
        effective_dataset, effective_label, batch_size,
        config.shuffle, config.train_ratio, true,
        partition_col, /*partition_value=*/0, num_workers,
        BatcherPhase::Train, kNoRatioSlices,
        static_cast<uint32_t>(config.dataloader_seed),
        config.balance_classes && !continuous_target,
        config.balance_mode,
        config.balance_target,
        static_cast<uint32_t>(std::max(0, config.balance_seed)),
        result.label_policy);
    result.arrow_val = std::make_unique<ArrowDatasetBatcher>(
        effective_dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/1, num_workers,
        BatcherPhase::Val, kNoRatioSlices,
        static_cast<uint32_t>(config.dataloader_seed), false, "none", "max", 42, result.label_policy);
    result.arrow_test = std::make_unique<ArrowDatasetBatcher>(
        effective_dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/2, num_workers,
        BatcherPhase::Test, kNoRatioSlices,
        static_cast<uint32_t>(config.dataloader_seed), false, "none", "max", 42, result.label_policy);
    // The Data Input's roles keep ID, Group, Weight and Ignore columns out of
    // the features (TOFIX129 D7a G1), in every split alike.
    result.arrow_train->ExcludeFeatureColumns(config.excluded_feature_columns);
    result.arrow_val->ExcludeFeatureColumns(config.excluded_feature_columns);
    result.arrow_test->ExcludeFeatureColumns(config.excluded_feature_columns);

    if (config.drop_last) {
        result.arrow_train->SetDropLast(true);
    }
    for (auto* batcher : {result.arrow_train.get(), result.arrow_val.get(), result.arrow_test.get()})
        ApplyRoleTargetTransform(config, effective_label, *batcher);

    result.num_train_samples = result.arrow_train->GetNumSamples();
    result.num_val_samples = result.arrow_val->GetNumSamples();
    result.num_test_samples = result.arrow_test->GetNumSamples();
    result.train = result.arrow_train.get();
    result.val = result.arrow_val.get();
    result.test = result.arrow_test.get();
    AttachTrainingBatcherPrefetchWrappers(result, config, "Arrow");
    spdlog::info("TrainingExecutor: Arrow split samples train={} val={} test={}",
                 result.num_train_samples, result.num_val_samples, result.num_test_samples);
    return result;
}

TrainingBatcherSet BuildParquetTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ParquetBackedDataset> dataset,
    const std::string& label_column,
    int batch_size) {

    TrainingBatcherSet result;
    const std::string class_label =
        !config.target.primary_column.empty() ? config.target.primary_column : label_column;
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    if (num_workers != config.num_workers) {
        spdlog::warn("TrainingExecutor: clamping Parquet num_workers from {} to {} based on platform",
                     config.num_workers, num_workers);
    }

    spdlog::info("TrainingExecutor: Using Parquet-backed dataset for training "
                 "(batch_size={}, shuffle={}, split_shuffle={}, train_ratio={:.2f}, time_series={}, num_workers={}, "
                 "prefetch_factor={}, seed={})",
                 batch_size, config.shuffle, config.dataset_roles.policy.shuffle, config.train_ratio,
                 config.is_time_series, num_workers, config.prefetch_factor,
                 config.dataloader_seed);

    const std::string partition_col = config.is_time_series
        ? kSplitPartitionColumn : "";
    const bool continuous_target = UsesContinuousTargetMetrics(config);
    const std::string effective_label =
        !config.target.primary_column.empty()
            ? config.target.primary_column
            : (config.is_time_series ? "y" : label_column);
    // The row split below decides each batcher's rows (a time series: its
    // partition column); the batchers' own ratio slices are not used.
    constexpr float kNoRatioSlices = 0.0f;

    // A row-level split (TOFIX154), one byte per row, by the in-memory path's
    // rules. A file the pipeline run marked (TOFIX178 S0-g2) keeps its
    // partition, as a marked table in memory does: the steps learned from
    // those Train rows (the marks were once ignored on disk, and the rows
    // split again by another rule). Every other file is split by the shared
    // rule with the ratios, seed and Shuffle BuildArrowTrainingBatchers
    // passes; all-Train needs no split. A time series keeps its partition
    // column. A split that cannot be made stops the build with the reason.
    const auto schema = dataset ? dataset->GetSchema() : nullptr;
    const bool marked = schema && schema->GetFieldIndex(kSplitPartitionColumn) >= 0;
    std::shared_ptr<const ParquetRowSplit> row_split;
    if (partition_col.empty() && dataset && (marked || config.train_ratio < 1.0f)) {
        const bool stratified = config.stratified && !continuous_target;
        const std::string stratify = !marked && stratified ? class_label : std::string();
        std::string split_error;
        const auto split = marked
            ? ParquetRowSplitFromPartition(*dataset, split_error)
            : BuildParquetRowSplit(*dataset, stratify,
                                   std::array<double, 3>{config.train_ratio, config.val_ratio, config.test_ratio},
                                   config.dataset_roles.policy.shuffle,
                                   static_cast<uint32_t>(std::max(0, config.split_seed)), split_error);
        if (!split) {
            throw std::runtime_error("the training, validation and test split could not be prepared: " + split_error);
        }
        spdlog::info("TrainingExecutor: Parquet row split{} train={} val={} test={} ({} in memory)",
                     marked ? " as the data steps marked the rows"
                            : stratify.empty() ? "" : " stratified by '" + stratify + "'",
                     split->counts[0], split->counts[1], split->counts[2], FormatDataBytes(split->bucket.size()));
        row_split = split;
    }

    // The run's label policy from the Train bucket's rows, the Validation and
    // Test rows checked against it, a row group at a time, before any
    // batcher reads a label (as in memory).
    if (dataset && partition_col.empty())
        result.label_policy = ParquetLabelPolicy(config, *dataset, effective_label, row_split.get());
    if (dataset && !config.is_time_series && !continuous_target) {
        const auto label_schema = dataset->GetSchema();
        const int position = label_schema ? label_schema->GetFieldIndex(class_label) : -1;
        if (result.label_policy && !result.label_policy->classes.empty()) {
            result.label_classes = result.label_policy->classes;
        } else if (position >= 0) {
            // Class numbers from a Text Tokenizer carry their names.
            result.label_classes = ClassNamesOfField(*label_schema->field(position));
        }
    }

    result.parquet_train = std::make_unique<ParquetArrowBatcher>(
        dataset, effective_label, batch_size,
        config.shuffle, config.train_ratio, true,
        partition_col, /*partition_value=*/0, num_workers,
        BatcherPhase::Train, kNoRatioSlices,
        static_cast<uint32_t>(config.dataloader_seed), result.label_policy);
    result.parquet_val = std::make_unique<ParquetArrowBatcher>(
        dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/1, num_workers,
        BatcherPhase::Val, kNoRatioSlices,
        static_cast<uint32_t>(config.dataloader_seed), result.label_policy);
    result.parquet_test = std::make_unique<ParquetArrowBatcher>(
        dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/2, num_workers,
        BatcherPhase::Test, kNoRatioSlices,
        static_cast<uint32_t>(config.dataloader_seed), result.label_policy);
    result.parquet_train->ExcludeFeatureColumns(config.excluded_feature_columns);
    result.parquet_val->ExcludeFeatureColumns(config.excluded_feature_columns);
    result.parquet_test->ExcludeFeatureColumns(config.excluded_feature_columns);
    if (row_split) {
        result.parquet_train->SetRowSplit(row_split);
        result.parquet_val->SetRowSplit(row_split);
        result.parquet_test->SetRowSplit(row_split);
    }
    // After the split: balancing counts the train split's classes (TOFIX157 A3).
    if (config.balance_classes && !continuous_target)
        result.parquet_train->SetClassBalancing(config.balance_mode, config.balance_target,
                                                static_cast<uint32_t>(std::max(0, config.balance_seed)));

    if (config.drop_last) {
        result.parquet_train->SetDropLast(true);
    }
    for (auto* batcher : {result.parquet_train.get(), result.parquet_val.get(), result.parquet_test.get()})
        ApplyRoleTargetTransform(config, effective_label, *batcher);

    result.num_train_samples = result.parquet_train->GetNumSamples();
    result.num_val_samples = result.parquet_val->GetNumSamples();
    result.num_test_samples = result.parquet_test->GetNumSamples();
    result.train = result.parquet_train.get();
    result.val = result.parquet_val.get();
    result.test = result.parquet_test.get();
    AttachTrainingBatcherPrefetchWrappers(result, config, "Parquet");
    spdlog::info("TrainingExecutor: Parquet split samples train={} val={} test={}",
                 result.num_train_samples, result.num_val_samples, result.num_test_samples);
    return result;
}

ResolvedTabularBatcherBuildResult BuildResolvedTabularTrainingBatchers(
    TrainingConfiguration& config,
    const ResolvedTabularDatasets& datasets,
    int batch_size) {
    ResolvedTabularBatcherBuildResult result;
    const auto& partitions = config.dataset_roles;
    if (!partitions.train.IsSupplied()) {
        result.error_message =
            "resolved tabular partitions do not contain a Training source";
        return result;
    }

    if (datasets.train_sparse || datasets.dev_sparse || datasets.test_sparse) {
        return BuildResolvedSparseTrainingBatchers(
            config, datasets, batch_size);
    }

    if (!datasets.train_arrow && !datasets.train_parquet) {
        result.error_message = "Training Dataset '" +
            partitions.train.dataset_name +
            "' is not a registered Arrow or Parquet source";
        return result;
    }
    // A joined role is read from the Training table (its partition 1 / 2).
    const bool external_dev = partitions.dev.IsSupplied() && !partitions.dev.joined_to_training;
    const bool external_test = partitions.test.IsSupplied() && !partitions.test.joined_to_training;
    if (external_dev &&
        !datasets.dev_arrow && !datasets.dev_parquet) {
        result.error_message = "Validation Dataset '" +
            partitions.dev.dataset_name +
            "' is not a registered Arrow or Parquet source";
        return result;
    }
    if (external_test &&
        !datasets.test_arrow && !datasets.test_parquet) {
        result.error_message = "Test Dataset '" +
            partitions.test.dataset_name +
            "' is not a registered Arrow or Parquet source";
        return result;
    }

    config.train_ratio = partitions.policy.train_ratio;
    config.val_ratio = partitions.policy.dev_ratio;
    config.test_ratio = partitions.policy.test_ratio;
    config.split_seed = partitions.policy.seed;
    config.stratified = partitions.policy.stratified;
    config.has_data_split = true;

    // Construct derived roles from Train without prefetch wrappers. Supplied
    // roles are installed before wrappers are attached, keeping each wrapper
    // and its concrete owner in one final assembly step.
    auto assembly_config = config;
    assembly_config.prefetch_factor = 0;

    // ArrowDatasetBatcher and ParquetArrowBatcher express derived slices as
    // Train, then Val, then Test. If Dev is supplied but Test is not, build the
    // remaining Train-derived holdout in the Val slot and move that owner to
    // Test before installing the external Dev owner below.
    if (external_dev && !partitions.test.IsSupplied()) {
        assembly_config.val_ratio = partitions.policy.test_ratio;
        assembly_config.test_ratio = 0.0f;
    }
    // The split's Shuffle is partitions.policy.shuffle itself: the builders
    // read it there. A split or a label that cannot be read fails the build
    // with the reason. The label policy comes from the Training table's
    // Train rows; a supplied Validation / Test table is checked against it
    // (owner Q14: its classes once joined one vocabulary over every table,
    // which renumbered Train's).
    std::shared_ptr<const LabelPolicy> label_policy;
    try {
        result.batchers = datasets.train_arrow
            ? BuildArrowTrainingBatchers(
                  assembly_config,
                  datasets.train_arrow,
                  partitions.train.label_column,
                  batch_size)
            : BuildParquetTrainingBatchers(
                  assembly_config,
                  datasets.train_parquet,
                  partitions.train.label_column,
                  batch_size);
        label_policy = result.batchers.label_policy;
        if (label_policy && external_dev)
            CheckSuppliedRoleLabels(*label_policy, datasets.dev_arrow, datasets.dev_parquet,
                                    partitions.dev.label_column, 1);
        if (label_policy && external_test)
            CheckSuppliedRoleLabels(*label_policy, datasets.test_arrow, datasets.test_parquet,
                                    partitions.test.label_column, 2);
    } catch (const std::exception& error) {
        result.error_message = error.what();
        return result;
    }

    if (external_dev && !partitions.test.IsSupplied()) {
        result.batchers.arrow_test = std::move(result.batchers.arrow_val);
        result.batchers.parquet_test = std::move(result.batchers.parquet_val);
        result.batchers.val = nullptr;
        result.batchers.test = result.batchers.arrow_test
            ? static_cast<IBatcher*>(result.batchers.arrow_test.get())
            : static_cast<IBatcher*>(result.batchers.parquet_test.get());
    }

    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    const auto make_arrow_role = [&](const std::shared_ptr<ArrowDataset>& dataset,
                                     const std::string& label_column) {
        auto batcher = std::make_unique<ArrowDatasetBatcher>(
            dataset, label_column, batch_size, false, 1.0f, true, "", 0,
            num_workers, BatcherPhase::Train, 0.0f,
            static_cast<uint32_t>(config.dataloader_seed), false, "none", "max", 42, label_policy);
        batcher->ExcludeFeatureColumns(config.excluded_feature_columns);
        return batcher;
    };
    const auto make_parquet_role = [&, batch_size](
        const std::shared_ptr<ParquetBackedDataset>& dataset,
        const std::string& label_column) {
        auto batcher = std::make_unique<ParquetArrowBatcher>(
            dataset, label_column, batch_size, false, 1.0f, true, "", 0,
            num_workers, BatcherPhase::Train, 0.0f,
            static_cast<uint32_t>(config.dataloader_seed), label_policy);
        batcher->ExcludeFeatureColumns(config.excluded_feature_columns);
        return batcher;
    };

    if (external_dev && datasets.dev_arrow) {
        result.batchers.parquet_val.reset();
        result.batchers.arrow_val = make_arrow_role(
            datasets.dev_arrow, partitions.dev.label_column);
        result.batchers.val = result.batchers.arrow_val.get();
    } else if (external_dev && datasets.dev_parquet) {
        result.batchers.arrow_val.reset();
        result.batchers.parquet_val = make_parquet_role(
            datasets.dev_parquet, partitions.dev.label_column);
        result.batchers.val = result.batchers.parquet_val.get();
    }
    if (external_test && datasets.test_arrow) {
        result.batchers.parquet_test.reset();
        result.batchers.arrow_test = make_arrow_role(
            datasets.test_arrow, partitions.test.label_column);
        result.batchers.test = result.batchers.arrow_test.get();
    } else if (external_test && datasets.test_parquet) {
        result.batchers.arrow_test.reset();
        result.batchers.parquet_test = make_parquet_role(
            datasets.test_parquet, partitions.test.label_column);
        result.batchers.test = result.batchers.parquet_test.get();
    }

    // A supplied table gets the same target form as Train. A role joined to
    // the Training table is a slice of the split, transformed with Train's
    // label already: transforming it again with the role's own label column
    // looked for targets that table does not have.
    const auto apply_role_transforms = [&](const std::unique_ptr<ArrowDatasetBatcher>& arrow,
                                           const std::unique_ptr<ParquetArrowBatcher>& parquet,
                                           const std::string& label_column) {
        if (arrow) ApplyRoleTargetTransform(config, label_column, *arrow);
        else if (parquet) ApplyRoleTargetTransform(config, label_column, *parquet);
    };
    if (external_dev && result.batchers.val) {
        apply_role_transforms(result.batchers.arrow_val, result.batchers.parquet_val, partitions.dev.label_column);
    }
    if (external_test && result.batchers.test) {
        apply_role_transforms(result.batchers.arrow_test, result.batchers.parquet_test, partitions.test.label_column);
    }

    result.batchers.num_train_samples = result.batchers.train
        ? result.batchers.train->GetNumSamples() : 0;
    result.batchers.num_val_samples = result.batchers.val
        ? result.batchers.val->GetNumSamples() : 0;
    result.batchers.num_test_samples = result.batchers.test
        ? result.batchers.test->GetNumSamples() : 0;
    FinalizePartitionManifest(
        config.dataset_roles,
        static_cast<int64_t>(result.batchers.num_train_samples),
        static_cast<int64_t>(result.batchers.num_val_samples),
        static_cast<int64_t>(result.batchers.num_test_samples));
    AttachTrainingBatcherPrefetchWrappers(
        result.batchers, config, "resolved tabular partitions");

    spdlog::info(
        "Resolved tabular partitions: train={} dev={} test={} samples; "
        "external dev={}, external test={}",
        result.batchers.num_train_samples,
        result.batchers.num_val_samples,
        result.batchers.num_test_samples,
        partitions.dev.IsSupplied(),
        partitions.test.IsSupplied());
    return result;
}

RoleBatchers TakeRoleBatchers(TrainingBatcherSet batchers) {
    auto take = [](std::unique_ptr<IBatcher> prefetch,
                   std::unique_ptr<ArrowDatasetBatcher> arrow,
                   std::unique_ptr<ParquetArrowBatcher> parquet,
                   std::unique_ptr<SparseFeatureDatasetBatcher> sparse) {
        std::shared_ptr<IBatcher> source;
        if (arrow) {
            source = std::shared_ptr<IBatcher>(std::move(arrow));
        } else if (parquet) {
            source = std::shared_ptr<IBatcher>(std::move(parquet));
        } else if (sparse) {
            source = std::shared_ptr<IBatcher>(std::move(sparse));
        }

        if (!prefetch) {
            return source;
        }

        // ApplyPrefetchWrappers initially uses a non-owning reference so the
        // concrete batchers remain inspectable in TrainingBatcherSet. When the
        // set crosses into resolved-role ownership, transfer that concrete
        // source into the wrapper before the local owners are destroyed.
        // Otherwise the wrapper retains a dangling pointer and crashes on its
        // first GetNumSamples/GetNextBatch call.
        auto* wrapper = static_cast<PrefetchBatcher*>(prefetch.get());
        wrapper->AdoptSourceOwnership(std::move(source));
        return std::shared_ptr<IBatcher>(std::move(prefetch));
    };

    RoleBatchers resolved;
    resolved.labels = std::move(batchers.label_policy);
    resolved.train = take(std::move(batchers.prefetch_train),
                          std::move(batchers.arrow_train),
                          std::move(batchers.parquet_train),
                          std::move(batchers.sparse_train));
    resolved.dev = take(std::move(batchers.prefetch_val),
                        std::move(batchers.arrow_val),
                        std::move(batchers.parquet_val),
                        std::move(batchers.sparse_val));
    resolved.test = take(std::move(batchers.prefetch_test),
                         std::move(batchers.arrow_test),
                         std::move(batchers.parquet_test),
                         std::move(batchers.sparse_test));
    return resolved;
}
} // namespace cyxwiz
