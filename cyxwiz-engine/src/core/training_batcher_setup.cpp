#include "training_batcher_setup.h"
#include "training_executor.h"

#include "arrow_dataset.h"
#include "data_budget.h"
#include "label_column_resolver.h"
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
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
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
    // Balanced weights are resolved only after the batchers exist, so the
    // request itself picks class-index targets: a weighted loss over them is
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

std::string FormatFloatVector(const std::vector<float>& values) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) out << ", ";
        out << std::setprecision(8) << values[i];
    }
    out << "]";
    return out.str();
}

// A Data Split with no Validation share and a Test share, sliced in row
// order. The batchers give Validation every row after Train when its share is
// 0 (their two-way rule), so that slice is the Test holdout and the Test
// slice is empty: the caller swaps the two.
// The shared split rule (split_partitioning.h, TOFIX178 S0-g1) marks each
// row's partition for every Data Split: a stratified one, one that shuffles (a
// seeded shuffle over its three shares, like scikit-learn's
// train_test_split), and one that does not (contiguous slices in row order,
// with the rule's largest-remainder counts). Without a Data Split, or for time
// series, the rows keep the contiguous two-way slices. An unshuffled Data
// Split once took the batchers' floor slicing instead, so 53 rows at
// 0.7 / 0.15 / 0.15 split 37 / 7 / 9 there and 37 / 8 / 8 when a pipeline run
// had marked them (TOFIX228 1.6, the level 3 oracle).
bool UsesSharedSplitRule(const TrainingConfiguration& config) {
    return !config.is_time_series && (config.stratified || config.has_data_split);
}

bool HoldoutIsTestOnly(const TrainingConfiguration& config) {
    return config.has_data_split && config.val_ratio <= 0.0f && config.test_ratio > 0.0f;
}

} // namespace

void AttachTrainingBatcherPrefetchWrappers(
    TrainingBatcherSet& batchers,
    const TrainingConfiguration& config,
    const char* dataset_kind) {
    ApplyPrefetchWrappers(batchers, config, dataset_kind);
}

std::vector<std::string> TrainingFeatureColumnNames(const TrainingConfiguration& config,
                                                    const std::shared_ptr<arrow::Schema>& schema,
                                                    const std::string& label_column) {
    const int label_index = ResolveLabelColumnIndex(schema, TrainingLabelColumn(config, label_column));
    if (label_index < 0) return {};
    // The label, then a continuous target's ordered columns (SetRegressionTargetWidth).
    std::vector<int> labels;
    for (const std::string& name : TrainingTargetColumns(config, schema->field(label_index)->name())) {
        const int index = schema->GetFieldIndex(name);
        if (index >= 0) labels.push_back(index);
    }
    // The builders' partition column is the run's own (kSplitPartitionColumn) or none.
    return NumericBatchFeatureColumnNames(schema, labels, kSplitPartitionColumn, config.excluded_feature_columns);
}

TrainingInputSizeResolution ResolveTabularTrainingInputSize(
    const TrainingConfiguration& config,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& label_column) {

    if (config.is_time_series) {
        return {config.input_size, true, true};
    }
    if (ResolveLabelColumnIndex(schema, TrainingLabelColumn(config, label_column)) >= 0) {
        return {TrainingFeatureColumnNames(config, schema, label_column).size(), false, true};
    }
    return {NumericBatchFeatureColumnNames(schema, {}, {}, config.excluded_feature_columns).size(), false, false};
}

bool IsBalancedClassWeightRequest(const TrainingConfiguration& config) {
    if (config.loss_type != gui::NodeType::CrossEntropyLoss) return false;
    const auto it = config.loss_params.find("class_weight");
    return it != config.loss_params.end() && LowerAscii(TrimAscii(it->second)) == "balanced";
}

void ResolveBalancedClassWeights(TrainingConfiguration& config, const IBatcher* train) {
    if (!IsBalancedClassWeightRequest(config)) return;
    const auto refuse = [](const std::string& why) {
        throw std::runtime_error("class_weight=balanced cannot be computed: " + why +
                                 ". Set the loss's class weight to none, or give manual weights.");
    };
    if (config.is_time_series) refuse("time-series windows have no class counts");
    const auto counts = train ? train->TrainClassCounts() : std::nullopt;
    if (!counts) refuse("this training data cannot count the classes of its Train part");

    size_t class_count = config.output_size > 0 ? static_cast<size_t>(config.output_size)
                                                : config.preprocessing.num_classes;
    if (class_count == 0) class_count = counts->size();
    if (counts->size() > class_count)
        refuse("the Train part has class " + std::to_string(counts->size() - 1) + ", outside the model's " +
               std::to_string(class_count) + " outputs");
    size_t total = 0;
    std::string missing;
    size_t missing_count = 0;
    for (size_t cls = 0; cls < class_count; ++cls) {
        const size_t rows = cls < counts->size() ? (*counts)[cls] : 0;
        total += rows;
        if (rows == 0 && missing_count++ < 5) missing += (missing.empty() ? "" : ", ") + std::to_string(cls);
    }
    if (missing_count > 0)
        refuse("the Train part has no rows of class " + missing + (missing_count > 5 ? " and others" : "") +
               ", so its weight would be infinite");

    std::vector<float> weights(class_count);
    std::string distribution;
    for (size_t cls = 0; cls < class_count; ++cls) {
        weights[cls] = static_cast<float>(static_cast<double>(total) /
                                          (static_cast<double>(class_count) * static_cast<double>((*counts)[cls])));
        distribution += (cls ? ", " : "") + std::to_string(cls) + ":" + std::to_string((*counts)[cls]);
    }
    config.loss_params["class_weight"] = "manual";
    config.loss_params["class_weights"] = FormatFloatVector(weights);
    spdlog::info("TrainingExecutor: balanced CrossEntropy class weights from the Train part's counts [{}] -> {}",
                 distribution, config.loss_params["class_weights"]);
}

std::shared_ptr<ArrowDataset> WithEncodedLabels(const std::shared_ptr<ArrowDataset>& dataset,
                                                const std::string& label_column,
                                                const LabelVocabulary& vocabulary) {
    if (!dataset || !TextLabelColumn(dataset->GetArrowTable(), label_column)) return dataset;
    auto encoded = EncodeLabelColumn(dataset->GetArrowTable(), label_column, vocabulary);
    if (!encoded.ok()) {
        throw std::runtime_error("label column '" + label_column + "': " + encoded.status().message());
    }
    return std::make_shared<ArrowDataset>(encoded.ValueOrDie(), dataset->GetName());
}

TrainingBatcherSet BuildArrowTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ArrowDataset> dataset,
    const std::string& label_column,
    int batch_size,
    std::shared_ptr<const LabelVocabulary> vocabulary) {

    TrainingBatcherSet result;

    // Text class labels become int32 indices before anything reads them, so
    // the stratified split, class weights and batchers all see numbers.
    const std::string class_label =
        !config.target.primary_column.empty() ? config.target.primary_column : label_column;
    if (dataset && !config.is_time_series && !UsesContinuousTargetMetrics(config)) {
        if (auto text = TextLabelColumn(dataset->GetArrowTable(), class_label)) {
            if (!vocabulary) vocabulary = std::make_shared<const LabelVocabulary>(BuildLabelVocabulary({text}));
            dataset = WithEncodedLabels(dataset, class_label, *vocabulary);
            result.label_classes = vocabulary->names;
            spdlog::info("TrainingExecutor: label column '{}' holds text; {} classes encoded in sorted order",
                         class_label, vocabulary->names.size());
        } else if (const auto table = dataset->GetArrowTable()) {
            // Class numbers from a Text Tokenizer carry their names.
            if (const auto field = table->schema()->GetFieldByName(class_label))
                result.label_classes = ClassNamesOfField(*field);
        }
    }
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    if (num_workers != config.num_workers) {
        spdlog::warn("TrainingExecutor: clamping Arrow num_workers from {} to {} based on platform",
                     config.num_workers, num_workers);
    }

    spdlog::info("TrainingExecutor: Using Arrow dataset for training "
                 "(batch_size={}, shuffle={}, train_ratio={:.2f}, time_series={}, num_workers={}, prefetch_factor={}, seed={})",
                 batch_size, config.shuffle, config.train_ratio,
                 config.is_time_series, num_workers, config.prefetch_factor,
                 config.dataloader_seed);

    // A table the pipeline run marked (TOFIX178 S0-g2) keeps its partition:
    // the steps learned from those Train rows.
    const bool marked = dataset && dataset->GetArrowTable() &&
        dataset->GetArrowTable()->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    std::string partition_col = config.is_time_series || marked
        ? kSplitPartitionColumn : "";
    auto effective_dataset = dataset;
    if (!marked && UsesSharedSplitRule(config)) {
        auto partitioned = AddSplitPartitionColumn(
            dataset ? dataset->GetArrowTable() : nullptr,
            SplitPartitionOptions{
                label_column,
                config.train_ratio,
                config.val_ratio,
                config.test_ratio,
                config.shuffle,
                static_cast<uint32_t>(std::max(0, config.split_seed)),
                config.stratified,
                "TrainingExecutor Arrow"});
        if (partitioned.ok()) {
            effective_dataset = std::make_shared<ArrowDataset>(
                partitioned.ValueOrDie(),
                dataset ? dataset->GetName() + "_stratified_split"
                        : "stratified_split");
            partition_col = kSplitPartitionColumn;
        } else {
            spdlog::warn("TrainingExecutor: stratified Arrow DataSplit "
                         "could not be prepared ({}); falling back to "
                         "global train/validation/test slicing",
                         partitioned.status().ToString());
        }
    }
    const bool continuous_target = UsesContinuousTargetMetrics(config);
    const std::string effective_label = TrainingLabelColumn(config, label_column);
    const float effective_val_ratio =
        !partition_col.empty() ? 0.0f :
        (config.has_data_split ? config.val_ratio : 0.0f);

    result.arrow_train = std::make_unique<ArrowDatasetBatcher>(
        effective_dataset, effective_label, batch_size,
        config.shuffle, config.train_ratio, true,
        partition_col, /*partition_value=*/0, num_workers,
        BatcherPhase::Train, effective_val_ratio,
        static_cast<uint32_t>(config.dataloader_seed),
        config.balance_classes && !continuous_target,
        config.balance_mode,
        config.balance_target,
        static_cast<uint32_t>(std::max(0, config.balance_seed)));
    result.arrow_val = std::make_unique<ArrowDatasetBatcher>(
        effective_dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/1, num_workers,
        BatcherPhase::Val, effective_val_ratio,
        static_cast<uint32_t>(config.dataloader_seed));
    result.arrow_test = std::make_unique<ArrowDatasetBatcher>(
        effective_dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/2, num_workers,
        BatcherPhase::Test, effective_val_ratio,
        static_cast<uint32_t>(config.dataloader_seed));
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

    // A stratified or time-series split marks each row's partition instead.
    if (partition_col.empty() && HoldoutIsTestOnly(config)) std::swap(result.arrow_val, result.arrow_test);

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
    int batch_size,
    std::shared_ptr<const LabelVocabulary> vocabulary) {

    TrainingBatcherSet result;

    // Text class labels: the batchers map them through one vocabulary read
    // from the label column (the data stays on disk).
    const std::string class_label =
        !config.target.primary_column.empty() ? config.target.primary_column : label_column;
    if (dataset && !config.is_time_series && !UsesContinuousTargetMetrics(config)) {
        const auto schema = dataset->GetSchema();
        const int position = schema ? schema->GetFieldIndex(class_label) : -1;
        if (position >= 0 && IsTextLabelType(*schema->field(position)->type())) {
            if (!vocabulary) {
                auto column = dataset->ReadColumn(class_label);
                if (!column) throw std::runtime_error("label column '" + class_label + "' could not be read");
                vocabulary = std::make_shared<const LabelVocabulary>(BuildLabelVocabulary({column}));
            }
            result.label_classes = vocabulary->names;
            spdlog::info("TrainingExecutor: label column '{}' holds text; {} classes in sorted order",
                         class_label, vocabulary->names.size());
        } else if (position >= 0) {
            // Class numbers from a Text Tokenizer carry their names.
            result.label_classes = ClassNamesOfField(*schema->field(position));
        }
    }
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    if (num_workers != config.num_workers) {
        spdlog::warn("TrainingExecutor: clamping Parquet num_workers from {} to {} based on platform",
                     config.num_workers, num_workers);
    }

    spdlog::info("TrainingExecutor: Using Parquet-backed dataset for training "
                 "(batch_size={}, shuffle={}, train_ratio={:.2f}, time_series={}, num_workers={}, prefetch_factor={}, seed={})",
                 batch_size, config.shuffle, config.train_ratio,
                 config.is_time_series, num_workers, config.prefetch_factor,
                 config.dataloader_seed);

    const std::string partition_col = config.is_time_series
        ? kSplitPartitionColumn : "";
    const bool continuous_target = UsesContinuousTargetMetrics(config);
    const std::string effective_label = TrainingLabelColumn(config, label_column);
    const float effective_val_ratio =
        config.has_data_split ? config.val_ratio : 0.0f;

    result.parquet_train = std::make_unique<ParquetArrowBatcher>(
        dataset, effective_label, batch_size,
        config.shuffle, config.train_ratio, true,
        partition_col, /*partition_value=*/0, num_workers,
        BatcherPhase::Train, effective_val_ratio,
        static_cast<uint32_t>(config.dataloader_seed), vocabulary);
    result.parquet_val = std::make_unique<ParquetArrowBatcher>(
        dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/1, num_workers,
        BatcherPhase::Val, effective_val_ratio,
        static_cast<uint32_t>(config.dataloader_seed), vocabulary);
    result.parquet_test = std::make_unique<ParquetArrowBatcher>(
        dataset, effective_label, batch_size,
        false, config.train_ratio, false,
        partition_col, /*partition_value=*/2, num_workers,
        BatcherPhase::Test, effective_val_ratio,
        static_cast<uint32_t>(config.dataloader_seed), vocabulary);
    result.parquet_train->ExcludeFeatureColumns(config.excluded_feature_columns);
    result.parquet_val->ExcludeFeatureColumns(config.excluded_feature_columns);
    result.parquet_test->ExcludeFeatureColumns(config.excluded_feature_columns);

    // A row-level split (TOFIX154), by the in-memory path's rules: its
    // contiguous slices, or with a stratified Data Split each class's share
    // (ratios and seed as BuildArrowTrainingBatchers passes them). One byte
    // per row. Time series keep their partition column; all-Train needs none.
    if (partition_col.empty() && dataset && config.train_ratio < 1.0f) {
        const bool stratified = config.stratified && !continuous_target;
        const std::string stratify = stratified ? class_label : std::string();
        const bool shared_rule = stratified || UsesSharedSplitRule(config);
        const std::array<double, 3> shares = shared_rule
            ? std::array<double, 3>{config.train_ratio, config.val_ratio, config.test_ratio}
            : std::array<double, 3>{config.train_ratio, effective_val_ratio, 0.0};
        {
            std::string split_error;
            auto split = BuildParquetRowSplit(*dataset, stratify, shares, config.shuffle, shared_rule,
                                              static_cast<uint32_t>(std::max(0, config.split_seed)), split_error);
            if (!split) throw std::runtime_error("Parquet split: " + split_error);
            spdlog::info("TrainingExecutor: Parquet row split{} train={} val={} test={} ({} in memory)",
                         stratify.empty() ? "" : " stratified by '" + stratify + "'", split->counts[0],
                         split->counts[1], split->counts[2], FormatDataBytes(split->bucket.size()));
            result.parquet_train->SetRowSplit(split);
            result.parquet_val->SetRowSplit(split);
            result.parquet_test->SetRowSplit(split);
        }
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

    // A stratified split gives every share its rows; a time series has its partitions.
    if (partition_col.empty() && !(config.stratified && !continuous_target) && !UsesSharedSplitRule(config) &&
        HoldoutIsTestOnly(config))
        std::swap(result.parquet_val, result.parquet_test);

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
    // Text labels: one vocabulary over every supplied partition, so Train,
    // Dev and Test number the classes alike (TOFIX145).
    std::shared_ptr<const LabelVocabulary> vocabulary;
    {
        std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
        const auto add_arrow = [&](const std::shared_ptr<ArrowDataset>& dataset, const std::string& label) {
            if (dataset)
                if (auto column = TextLabelColumn(dataset->GetArrowTable(), label)) columns.push_back(column);
        };
        const auto add_parquet = [&](const std::shared_ptr<ParquetBackedDataset>& dataset, const std::string& label) {
            if (!dataset) return;
            const auto schema = dataset->GetSchema();
            const int position = schema ? schema->GetFieldIndex(label) : -1;
            if (position >= 0 && IsTextLabelType(*schema->field(position)->type()))
                if (auto column = dataset->ReadColumn(label)) columns.push_back(column);
        };
        add_arrow(datasets.train_arrow, partitions.train.label_column);
        add_parquet(datasets.train_parquet, partitions.train.label_column);
        add_arrow(datasets.dev_arrow, partitions.dev.label_column);
        add_parquet(datasets.dev_parquet, partitions.dev.label_column);
        add_arrow(datasets.test_arrow, partitions.test.label_column);
        add_parquet(datasets.test_parquet, partitions.test.label_column);
        if (!columns.empty()) vocabulary = std::make_shared<const LabelVocabulary>(BuildLabelVocabulary(columns));
    }
    result.batchers = datasets.train_arrow
        ? BuildArrowTrainingBatchers(
              assembly_config,
              datasets.train_arrow,
              partitions.train.label_column,
              batch_size,
              vocabulary)
        : BuildParquetTrainingBatchers(
              assembly_config,
              datasets.train_parquet,
              partitions.train.label_column,
              batch_size,
              vocabulary);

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
            vocabulary ? WithEncodedLabels(dataset, label_column, *vocabulary) : dataset,
            label_column, batch_size, false, 1.0f, true, "", 0,
            num_workers, BatcherPhase::Train, 0.0f,
            static_cast<uint32_t>(config.dataloader_seed));
        batcher->ExcludeFeatureColumns(config.excluded_feature_columns);
        return batcher;
    };
    const auto make_parquet_role = [&, batch_size](
        const std::shared_ptr<ParquetBackedDataset>& dataset,
        const std::string& label_column) {
        auto batcher = std::make_unique<ParquetArrowBatcher>(
            dataset, label_column, batch_size, false, 1.0f, true, "", 0,
            num_workers, BatcherPhase::Train, 0.0f,
            static_cast<uint32_t>(config.dataloader_seed), vocabulary);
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

ResolvedExternalBatchers TakeResolvedExternalBatchers(TrainingBatcherSet batchers) {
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

    ResolvedExternalBatchers resolved;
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
