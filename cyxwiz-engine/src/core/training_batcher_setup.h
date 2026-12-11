#pragma once

#include "dataset_batcher.h"
#include "label_vocabulary.h"
#include "graph_compiler.h"
#include "parquet_arrow_batcher.h"
#include "sparse_feature_dataset_batcher.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace arrow {
class Schema;
class Table;
}

namespace cyxwiz {

class ArrowDataset;
class ParquetBackedDataset;
class SparseFeatureDataset;
struct ResolvedExternalBatchers;

struct TrainingBatcherSet {
    TrainingBatcherSet() = default;
    TrainingBatcherSet(TrainingBatcherSet&&) noexcept = default;
    TrainingBatcherSet(const TrainingBatcherSet&) = delete;
    TrainingBatcherSet& operator=(const TrainingBatcherSet&) = delete;

    TrainingBatcherSet& operator=(TrainingBatcherSet&& other) noexcept {
        if (this != &other) {
            TrainingBatcherSet incoming(std::move(other));
            Swap(incoming);
        }
        return *this;
    }

    std::unique_ptr<ArrowDatasetBatcher> arrow_train;
    std::unique_ptr<ArrowDatasetBatcher> arrow_val;
    std::unique_ptr<ArrowDatasetBatcher> arrow_test;
    std::unique_ptr<ParquetArrowBatcher> parquet_train;
    std::unique_ptr<ParquetArrowBatcher> parquet_val;
    std::unique_ptr<ParquetArrowBatcher> parquet_test;
    std::unique_ptr<SparseFeatureDatasetBatcher> sparse_train;
    std::unique_ptr<SparseFeatureDatasetBatcher> sparse_val;
    std::unique_ptr<SparseFeatureDatasetBatcher> sparse_test;
    std::unique_ptr<IBatcher> prefetch_train;
    std::unique_ptr<IBatcher> prefetch_val;
    std::unique_ptr<IBatcher> prefetch_test;
    // Class names of a text label column, in index order (TOFIX145); empty
    // for numeric labels.
    std::vector<std::string> label_classes;
    IBatcher* train = nullptr;
    IBatcher* val = nullptr;
    IBatcher* test = nullptr;
    size_t num_train_samples = 0;
    size_t num_val_samples = 0;
    size_t num_test_samples = 0;

    void Swap(TrainingBatcherSet& other) noexcept {
        using std::swap;
        swap(arrow_train, other.arrow_train);
        swap(arrow_val, other.arrow_val);
        swap(arrow_test, other.arrow_test);
        swap(parquet_train, other.parquet_train);
        swap(parquet_val, other.parquet_val);
        swap(parquet_test, other.parquet_test);
        swap(sparse_train, other.sparse_train);
        swap(sparse_val, other.sparse_val);
        swap(sparse_test, other.sparse_test);
        swap(prefetch_train, other.prefetch_train);
        swap(prefetch_val, other.prefetch_val);
        swap(prefetch_test, other.prefetch_test);
        swap(train, other.train);
        swap(val, other.val);
        swap(test, other.test);
        swap(num_train_samples, other.num_train_samples);
        swap(num_val_samples, other.num_val_samples);
        swap(num_test_samples, other.num_test_samples);
        swap(label_classes, other.label_classes);
    }
};

struct TrainingInputSizeResolution {
    size_t input_size = 0;
    bool used_compiled_override = false;
    bool has_separate_label_column = false;
};

struct ResolvedTabularBatcherBuildResult {
    TrainingBatcherSet batchers;
    std::string error_message;

    bool ok() const {
        return error_message.empty() && batchers.train != nullptr;
    }
};

struct ResolvedTabularDatasets {
    std::shared_ptr<ArrowDataset> train_arrow;
    std::shared_ptr<ParquetBackedDataset> train_parquet;
    std::shared_ptr<ArrowDataset> dev_arrow;
    std::shared_ptr<ParquetBackedDataset> dev_parquet;
    std::shared_ptr<ArrowDataset> test_arrow;
    std::shared_ptr<ParquetBackedDataset> test_parquet;
    std::shared_ptr<const SparseFeatureDataset> train_sparse;
    std::shared_ptr<const SparseFeatureDataset> dev_sparse;
    std::shared_ptr<const SparseFeatureDataset> test_sparse;
};

// The model's inputs by name, in training order: the feature columns the
// Arrow and Parquet training batchers of `config` read from `schema`
// (NumericBatchFeatureColumns with the run's label set - TrainingLabelColumn
// and a continuous target's ordered columns -, its partition column and the
// roles' excluded columns). Empty when the label is not in `schema`.
std::vector<std::string> TrainingFeatureColumnNames(const TrainingConfiguration& config,
                                                    const std::shared_ptr<arrow::Schema>& schema,
                                                    const std::string& label_column);

// The model's input width: the numeric feature columns the batcher reads
// (TrainingFeatureColumnNames; without a label column every numeric column
// but the run's own "__" columns); a time series keeps the compiler's width.
TrainingInputSizeResolution ResolveTabularTrainingInputSize(
    const TrainingConfiguration& config,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& label_column);

// class_weight=balanced on a Cross Entropy loss.
bool IsBalancedClassWeightRequest(const TrainingConfiguration& config);

// Resolves class_weight=balanced from the Train part's class counts
// (`train` is the run's Train batcher): weight_c = n / (K * n_c), as
// scikit-learn's "balanced", written to the config as manual class_weights.
// The one place for every kind of data (TOFIX223 0.16: only the in-memory
// table path did it; every other path trained unweighted). Throws
// std::runtime_error with the reason when it cannot be computed; does
// nothing when balanced is not requested.
void ResolveBalancedClassWeights(TrainingConfiguration& config, const IBatcher* train);

// A text label column is encoded to class indices first, over `vocabulary`
// when given (shared by separately supplied partitions), else over the
// dataset's own column; throws std::runtime_error when that fails.
TrainingBatcherSet BuildArrowTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ArrowDataset> dataset,
    const std::string& label_column,
    int batch_size,
    std::shared_ptr<const LabelVocabulary> vocabulary = nullptr);

TrainingBatcherSet BuildParquetTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ParquetBackedDataset> dataset,
    const std::string& label_column,
    int batch_size,
    std::shared_ptr<const LabelVocabulary> vocabulary = nullptr);

// The dataset with its text label column as int32 class indices over
// `vocabulary`; the dataset itself when the label is not text.
std::shared_ptr<ArrowDataset> WithEncodedLabels(const std::shared_ptr<ArrowDataset>& dataset,
                                                const std::string& label_column,
                                                const LabelVocabulary& vocabulary);

TrainingBatcherSet BuildSparseTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<const SparseFeatureDataset> dataset,
    int batch_size);

ResolvedTabularBatcherBuildResult BuildResolvedTabularTrainingBatchers(
    TrainingConfiguration& config,
    const ResolvedTabularDatasets& datasets,
    int batch_size);

ResolvedTabularBatcherBuildResult BuildResolvedSparseTrainingBatchers(
    TrainingConfiguration& config,
    const ResolvedTabularDatasets& datasets,
    int batch_size);

void AttachTrainingBatcherPrefetchWrappers(
    TrainingBatcherSet& batchers,
    const TrainingConfiguration& config,
    const char* dataset_kind);

ResolvedExternalBatchers TakeResolvedExternalBatchers(TrainingBatcherSet batchers);

} // namespace cyxwiz
