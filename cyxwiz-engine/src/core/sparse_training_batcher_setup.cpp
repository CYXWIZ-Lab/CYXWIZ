#include "training_batcher_setup.h"

#include "classification_decision.h"
#include "sparse_feature_dataset.h"
#include "split_row_order.h"

#include <arrow/type.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {
namespace {

void ValidateSparseTrainingContract(
    const TrainingConfiguration& config,
    const SparseFeatureDataset& dataset) {
    if (config.sequence_batch.enabled || config.is_time_series) {
        throw std::invalid_argument(
            "Sparse text feature training does not support sequence or "
            "time-series batch contracts");
    }
    if (!dataset.GetLabels()) {
        throw std::invalid_argument(
            "Sparse text feature training requires labels");
    }
    if (UsesTimeToEventTargets(config)) {
        throw std::invalid_argument(
            "Sparse text feature training reads one target column; a time-to-event target (a time and an event "
            "column) trains on table rows");
    }
    if (UsesContinuousTargetMetrics(config) && config.target.width > 1) {
        throw std::invalid_argument(
            "Sparse text feature training currently supports one target "
            "column per dataset");
    }
}

// The run's label policy over a sparse set's labels: the Train part's rows
// make it, the Validation and Test parts' rows are checked against it (as a
// table's, training_batcher_setup.cpp). Null when the run reads no class
// label (RunLabelMode) or a binary loss's targets are 0..1 (read as they are).
std::shared_ptr<const LabelPolicy> SparseLabelPolicy(const TrainingConfiguration& config,
                                                     const SparseFeatureDataset& dataset,
                                                     const TrainingBatcherSet& set) {
    const LabelMode mode = RunLabelMode(config);
    if (mode == LabelMode::None || !dataset.GetLabels()) return nullptr;
    std::vector<int8_t> parts(static_cast<size_t>(dataset.GetNumRows()), -1);
    const auto mark = [&parts](const SparseFeatureDatasetBatcher* batcher, int8_t part) {
        if (!batcher) return;
        for (const size_t row : batcher->PartRows()) parts[row] = part;
    };
    mark(set.sparse_train.get(), 0);
    mark(set.sparse_val.get(), 1);
    mark(set.sparse_test.get(), 2);
    const std::string column = dataset.GetLabelName().empty() ? std::string("label") : dataset.GetLabelName();
    LabelPass pass(mode, column, RunClassOutputs(config));
    pass.Add(*dataset.GetLabels(), parts.data());
    return RunLabelPolicy(config, pass);
}

// A supplied sparse Validation / Test set not joined to the Training set:
// Train's role transform and fitted target transform (SuppliedRoleTransform,
// owner Q20), its labels checked against the Train part's classes (Q14).
std::unique_ptr<SparseFeatureDatasetBatcher> MakeExternalSparseRole(
    TrainingConfiguration& config,
    const std::shared_ptr<const SparseFeatureDataset>& dataset,
    int batch_size,
    BatcherPhase phase,
    const RoleTransform& train_transform,
    const DatasetSourceRef& role) {
    const auto& label_policy = train_transform.labels;
    ValidateSparseTrainingContract(config, *dataset);
    auto batcher = std::make_unique<SparseFeatureDatasetBatcher>(
        dataset, static_cast<size_t>(batch_size), false, 1.0f, false,
        phase, 0.0f,
        static_cast<uint32_t>(config.dataloader_seed), false, "none", "max",
        static_cast<uint32_t>(config.dataloader_seed),
        MaterializationMemoryContext{}, false, true, true);
    if (label_policy) {
        // Its labels against the Train part's classes (owner Q14).
        LabelPass pass(label_policy->mode, label_policy->column, label_policy->num_classes);
        const int8_t part = phase == BatcherPhase::Test ? 2 : 1;
        for (const auto& chunk : dataset->GetLabels()->chunks()) pass.Add(*chunk, part);
        for (const auto& warning : pass.CheckAgainst(*label_policy)) spdlog::warn("TrainingExecutor: {}", warning);
    }
    batcher->SetRoleTransform(
        SuppliedRoleTransform(config, train_transform, role, phase == BatcherPhase::Test ? "Test" : "Validation"));
    batcher->SetLoader(HeldOutOrder(TableLoaderOrder(config, batch_size)));
    return batcher;
}

std::string SparseRoleCompatibilityError(
    const SparseFeatureDataset& train,
    const SparseFeatureDataset& role,
    const char* role_name) {
    if (train.GetNumFeatures() != role.GetNumFeatures()) {
        return std::string(role_name) + " sparse dataset has " +
            std::to_string(role.GetNumFeatures()) +
            " features, but Training has " +
            std::to_string(train.GetNumFeatures());
    }
    if (train.GetFeatureNames() != role.GetFeatureNames()) {
        return std::string(role_name) +
            " sparse vocabulary/order does not match Training; reuse the "
            "Training vectorizer fitted state in Transform Only mode";
    }
    if (!train.GetLabels() || !role.GetLabels()) {
        return std::string(role_name) +
            " sparse dataset and Training must both contain labels";
    }
    if (!train.GetLabels()->type()->Equals(role.GetLabels()->type())) {
        return std::string(role_name) + " sparse label type " +
            role.GetLabels()->type()->ToString() +
            " does not match Training label type " +
            train.GetLabels()->type()->ToString();
    }
    return {};
}

} // namespace

TrainingBatcherSet BuildSparseTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<const SparseFeatureDataset> dataset,
    int batch_size) {
    if (!dataset) {
        throw std::invalid_argument(
            "BuildSparseTrainingBatchers requires a dataset");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument(
            "BuildSparseTrainingBatchers batch_size must be positive");
    }
    ValidateSparseTrainingContract(config, *dataset);
    // The step that made the numbers left the table's other columns out: the
    // rows are kept together by the marks made before it, or not at all.
    if (const std::string& group = config.dataset_roles.policy.group_column; !group.empty() && dataset->GetPartition().empty())
        throw std::runtime_error("the rows of one '" + group + "' cannot be kept together in the split: the rows were not marked before the steps that "
                                 "made the sparse numbers, which is done for a table in memory. Raise the data budget so that the table is kept in "
                                 "memory, or keep no column together");

    TrainingBatcherSet result;
    // The shared split rule over the run's three shares, with or without a
    // Data Split, as a table splits (training_batcher_setup.cpp): shuffled by
    // the split's own Shuffle, not by the Data Loader's (`shuffle` below,
    // the batch order). It once applied only with a Data Split and batch
    // shuffling on; otherwise the rows were cut in file order.
    const auto make = [&](BatcherPhase phase) {
        return std::make_unique<SparseFeatureDatasetBatcher>(
            dataset, static_cast<size_t>(batch_size), false,
            config.train_ratio, phase == BatcherPhase::Train, phase, config.val_ratio,
            static_cast<uint32_t>(config.dataloader_seed), false, "none", "max", 42,
            MaterializationMemoryContext{}, config.stratified, false, true,
            SparseSplitRule{true, config.dataset_roles.policy.shuffle,
                            static_cast<uint32_t>(std::max(0, config.split_seed)),
                            config.test_ratio, UsesValueTargets(config)});
    };
    result.sparse_train = make(BatcherPhase::Train);
    result.sparse_val = make(BatcherPhase::Val);
    result.sparse_test = make(BatcherPhase::Test);

    // The run's label policy from the Train part, before any batch is read,
    // and the run's role transform on every part. Then the rows of the part's
    // batches, as the Data Loader says.
    result.label_policy = SparseLabelPolicy(config, *dataset, result);
    const RoleTransform transform = BuildRoleTransform(config, result.label_policy);
    for (auto* batcher : {result.sparse_train.get(), result.sparse_val.get(), result.sparse_test.get()})
        batcher->SetRoleTransform(transform);
    const RowOrderSettings order = TableLoaderOrder(config, batch_size);
    result.sparse_train->SetLoader(order);
    result.sparse_val->SetLoader(HeldOutOrder(order));
    result.sparse_test->SetLoader(HeldOutOrder(order));

    result.num_train_samples = result.sparse_train->GetNumSamples();
    result.num_val_samples = result.sparse_val->GetNumSamples();
    result.num_test_samples = result.sparse_test->GetNumSamples();
    result.train = result.sparse_train.get();
    result.val = result.sparse_val.get();
    result.test = result.sparse_test.get();
    AttachTrainingBatcherPrefetchWrappers(result, config, "sparse CSR");
    return result;
}

ResolvedTabularBatcherBuildResult BuildResolvedSparseTrainingBatchers(
    TrainingConfiguration& config,
    const ResolvedTabularDatasets& datasets,
    int batch_size) {
    ResolvedTabularBatcherBuildResult result;
    const auto& partitions = config.dataset_roles;
    if (!datasets.train_sparse) {
        result.error_message =
            "Sparse external roles cannot be mixed with an Arrow/Parquet "
            "Training dataset";
        return result;
    }
    // A joined role is read from the Training dataset (its partition 1 / 2).
    const bool external_dev = partitions.dev.IsSupplied() && !partitions.dev.joined_to_training;
    const bool external_test = partitions.test.IsSupplied() && !partitions.test.joined_to_training;
    if ((external_dev && !datasets.dev_sparse) ||
        (external_test && !datasets.test_sparse)) {
        result.error_message =
            "A sparse Training dataset requires supplied Dev/Test roles to "
            "use the same sparse feature representation";
        return result;
    }
    if (external_dev && datasets.dev_sparse) {
        result.error_message = SparseRoleCompatibilityError(
            *datasets.train_sparse, *datasets.dev_sparse, "Validation");
    }
    if (result.error_message.empty() && external_test && datasets.test_sparse) {
        result.error_message = SparseRoleCompatibilityError(
            *datasets.train_sparse, *datasets.test_sparse, "Test");
    }
    if (!result.error_message.empty()) {
        return result;
    }

    config.train_ratio = partitions.policy.train_ratio;
    config.val_ratio = partitions.policy.dev_ratio;
    config.test_ratio = partitions.policy.test_ratio;
    config.split_seed = partitions.policy.seed;
    config.stratified = partitions.policy.stratified;
    config.has_data_split = true;

    auto assembly_config = config;
    assembly_config.prefetch_factor = 0;
    if (external_dev && !partitions.test.IsSupplied()) {
        assembly_config.val_ratio = partitions.policy.test_ratio;
        assembly_config.test_ratio = 0.0f;
    }
    try {
        result.batchers = BuildSparseTrainingBatchers(
            assembly_config, datasets.train_sparse, batch_size);
        if (external_dev && !partitions.test.IsSupplied()) {
            result.batchers.sparse_test =
                std::move(result.batchers.sparse_val);
            result.batchers.val = nullptr;
            result.batchers.test = result.batchers.sparse_test.get();
        }
        const RoleTransform train_transform = BuildRoleTransform(config, result.batchers.label_policy);
        if (external_dev && datasets.dev_sparse) {
            result.batchers.sparse_val = MakeExternalSparseRole(
                config, datasets.dev_sparse, batch_size, BatcherPhase::Val, train_transform, partitions.dev);
            result.batchers.val = result.batchers.sparse_val.get();
        }
        if (external_test && datasets.test_sparse) {
            result.batchers.sparse_test = MakeExternalSparseRole(
                config, datasets.test_sparse, batch_size, BatcherPhase::Test, train_transform, partitions.test);
            result.batchers.test = result.batchers.sparse_test.get();
        }
    } catch (const std::exception& error) {
        result.error_message = error.what();
        return result;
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
        result.batchers, config, "resolved sparse CSR partitions");
    spdlog::info(
        "Resolved sparse partitions: train={} dev={} test={} samples; "
        "external dev={}, external test={}",
        result.batchers.num_train_samples,
        result.batchers.num_val_samples,
        result.batchers.num_test_samples,
        external_dev,
        external_test);
    return result;
}

} // namespace cyxwiz
