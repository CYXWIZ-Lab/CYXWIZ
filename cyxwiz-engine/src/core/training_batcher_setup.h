#pragma once

#include "dataset_batcher.h"
#include "label_policy.h"
#include "role_transform.h"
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
struct RoleBatchers;
struct SplitPartitionOptions;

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
    // The run's label policy from the Train rows (TOFIX242 2.4b); null when
    // the run reads no class label from a dataset column.
    std::shared_ptr<const LabelPolicy> label_policy;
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
        swap(label_policy, other.label_policy);
    }
};

struct TrainingInputSizeResolution {
    size_t input_size = 0;
    bool used_compiled_override = false;
    bool has_separate_label_column = false;
    // The run names a label column the table does not have: the run is
    // refused (no other column is read as the label, none as an input for it).
    bool label_column_missing{false};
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

// The Data Loader's order of a table's Train rows (LoaderRowOrder): targets read
// as values have no classes to balance, and rows of one size are counted, not
// measured (rows of padded tokens are not of one size).
RowOrderSettings TableLoaderOrder(const TrainingConfiguration& config, int batch_size);

// The shared split rule's options for an unmarked table of `config`, as the
// Arrow training batchers mark it: the graph's shares, shuffle and seed,
// stratified by the label (a continuous one by its quantile bins) or by a
// time-to-event target's event column. Train on all rows marks a table by it
// so its test rows are the ones training would read. A label no loss reads
// (TargetOrigin::Input) is taken as `schema`, the table's, stores it.
SplitPartitionOptions SharedSplitOptions(const TrainingConfiguration& config, const std::string& label_column,
                                         const char* log_context, const std::shared_ptr<arrow::Schema>& schema = nullptr);

// Stops a run on a table that came with its rows' marks when they part the rows
// the split is to keep together (MarksKeepGroups). Rows of a Validation or Test
// input of their own are the user's to choose.
void RequireMarksKeepGroups(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table);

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
// The label is `label_column` (or the run's target column) and nothing else:
// empty is no label.
TrainingInputSizeResolution ResolveTabularTrainingInputSize(
    const TrainingConfiguration& config,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& label_column);

// class_weight=balanced on a Cross Entropy loss (the policy builders work
// the weights out; the executor refuses a request no policy fills).
bool IsBalancedClassWeightRequest(const TrainingConfiguration& config);
bool AsksBalancedClassWeights(const CompiledLoss& loss);

// The label mode of a run's label policy (label_policy.h): ClassIndex or
// Binary when its objective reads a class label from a dataset column (the
// compiled target: required by the objective, from a dataset column, or not
// resolved by the graph, so from the column the caller names); None
// for every other run (no loss, graph-made targets such as forecast windows
// or causal LM tokens, RL, a continuous target, a time series), which then
// reads its rows exactly as without a policy. Image and audio classes (from
// the dataset's structure): ItemLabelPolicy.
LabelMode RunLabelMode(const TrainingConfiguration& config);

// The run's label policy from a finished label pass (LabelPass::Finish): its
// classes and Train counts, and the loss's class weights from those counts
// (class_weight=balanced: n / (K x n_c), as scikit-learn's "balanced"; the
// one place for every kind of data, TOFIX242 2.4c), logged once with its
// warnings. Throws std::runtime_error with the reason when balanced cannot be
// worked out (a class without Train rows, pair / triplet class ids).
std::shared_ptr<const LabelPolicy> RunLabelPolicy(const TrainingConfiguration& config, const LabelPass& pass);
// Train rows of these classes leave the run after its policy was made: its
// counts and balanced weights are of the rows that stay. Throws when such
// weights are asked for and a class has no row left.
void LeaveOutTrainRows(LabelPolicy& policy, const std::vector<int>& classes);

// The run's label policy of an image or audio set: `train_classes` holds the
// class of each Train item (its folder or CSV class, 0 to K-1), and
// `class_names` the set's class names in class order (the policy's classes:
// ClassOf takes a name). Counted per class output; a class outside the
// outputs is left to the batch's refusal, a negative one (no class) is a
// missing label. Null unless a class loss (Cross Entropy, NLL, Focal) reads
// the classes of the dataset's structure (the compiled target), and when the
// class count is not known. Logged once; throws as RunLabelPolicy.
std::shared_ptr<const LabelPolicy> ItemLabelPolicy(const TrainingConfiguration& config,
                                                   const std::vector<int>& train_classes,
                                                   const std::vector<std::string>& class_names);

// The label policy of a token-tagging or causal-LM run (TOFIX242 2.4f): the
// mode (SequenceTags, or CausalLM when the graph makes next-token targets),
// `outputs` (the tag or token vocabulary the batcher built) and the run's one
// ignore_index (RunIgnoreIndex: the loss's when it sets one), which the
// batcher fills the padded targets with and the loss and the metrics skip.
// The vocabularies themselves stay with the sequence batcher. Null for a run
// that is no sequence run.
std::shared_ptr<const LabelPolicy> SequenceLabelPolicy(const TrainingConfiguration& config, size_t outputs);

// Whether a sequence run's batches may be padded to their longest row
// (SequenceBatcherConfig::pad_to_longest_row) instead of the full length:
// every layer keeps each row's steps apart from its padding
// (KeepsSequenceAxis: causal attention, the layers that read the lengths,
// position-wise layers), so a shorter batch gives the same loss. Otherwise
// `why_not` names the first layer that reads the padding or needs the full
// length (a Flatten, a Dense over the steps, Cross Attention, ...). A
// configuration without layers has nothing that reads the padding.
bool SequenceBatchesPadToLongest(const TrainingConfiguration& config, std::string* why_not = nullptr);

// The model's class outputs a label policy fills: the One-Hot node's count,
// else the output width; 0 (not known) for pair / triplet class ids, which
// only group rows (the outputs are an embedding).
size_t RunClassOutputs(const TrainingConfiguration& config);

// The run's label policy over a table's label column, from the rows whose
// part (`parts`, one per row: 0 Train, 1 Validation, 2 Test) is 0, the other
// parts checked against it; every row is Train when `parts` is empty. Null
// when the run asks for none (RunLabelMode), the column is missing, or a
// binary loss's number targets are 0..1 (read as they are). Throws
// std::runtime_error with the reason (label_policy.h).
std::shared_ptr<const LabelPolicy> TableLabelPolicy(const TrainingConfiguration& config,
                                                    const std::shared_ptr<arrow::Table>& table,
                                                    const std::string& label_column,
                                                    const std::vector<int8_t>& parts = {});

// The compile's label check (TOFIX242 2.7c, TAB-03's compile side): the run's
// label pass over every row of `table`'s label column as Train rows, with the
// model's class outputs. Its refusal (a fraction, more different values than
// outputs), or empty when the policy takes the column or the run reads no
// class label from it. Never stricter than the run start: a value this pass
// refuses is refused there either as a Train value or as a Validation / Test
// value the Train rows lack. One pass per (table, column, mode, outputs) is
// kept, so the live compile does not read the column again.
std::string CompileLabelRefusal(const TrainingConfiguration& config,
                                const std::shared_ptr<arrow::Table>& table,
                                const std::string& label_column);

// The Embedding that reads a Text Tokenizer's token ids against the
// vocabulary they come from (TOFIX242 2.7e, TXT-19): the tokenizer writes its
// vocabulary size and pad id into its table (TextTokenVocabularyMetadata).
// `refusal`: the first Embedding's num_embeddings is below the vocabulary
// size (an id past its rows would stop the run at the first batch holding
// it); `warning`: its padding_idx is set and is not the pad id. Both empty for
// a table without the metadata (ids made elsewhere: no check), a sequence run
// (its batcher sets the rows) or a model without an Embedding.
struct TokenVocabularyCheck {
    std::string refusal;
    std::string warning;
    int embedding_node_id = -1;
    std::string embedding_name;
};
TokenVocabularyCheck CheckTokenVocabulary(const TrainingConfiguration& config,
                                          const std::shared_ptr<arrow::Schema>& schema);

// The Train, Validation and Test batchers of a table. Its rows are split by
// the shared rule (split_partitioning.h) over the run's three shares, with or
// without a Data Split, shuffled by the split's own Shuffle
// (config.dataset_roles.policy.shuffle; the Data Loader's shuffle orders the
// batches only); a table or file the pipeline run marked keeps its marks, and
// a time series its own split's. The label is `label_column` (the target's
// primary column when set): empty is no label, never a column picked by name.
// A class label goes through the run's label policy, made from the Train
// rows of the split with the Validation and Test rows checked against it
// (TableLabelPolicy; the result's label_policy). Every batcher gets the
// run's role transform (BuildRoleTransform). Stratified with a continuous
// target splits by its quantile bins, on disk as in memory. `given_labels`
// (Run Test's table read whole as the Test set, which has no Train rows of
// its own): pointing at the trained run's policy, every label cell is read
// through that one and checked against it (null: no class label), instead of
// a policy made from this table. Throws (std::runtime_error,
// std::invalid_argument) with the reason when a label is refused, the label
// column is not in the table, or the split cannot be made.
TrainingBatcherSet BuildArrowTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ArrowDataset> dataset,
    const std::string& label_column,
    int batch_size,
    const std::shared_ptr<const LabelPolicy>* given_labels = nullptr);

TrainingBatcherSet BuildParquetTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ParquetBackedDataset> dataset,
    const std::string& label_column,
    int batch_size,
    const std::shared_ptr<const LabelPolicy>* given_labels = nullptr);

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

// The Train part of a table as training reads it, for a run that reads the
// Train rows alone (the Smoke Run's prepared table): the table builder's
// split, label policy and role transform, and the model's input width the
// batcher gives.
struct TrainPartBatcher {
    std::unique_ptr<IBatcher> batcher;
    std::shared_ptr<const LabelPolicy> label_policy;
    size_t input_size = 0;
};
TrainPartBatcher BuildTrainPartBatcher(const TrainingConfiguration& config,
                                       std::shared_ptr<ArrowDataset> dataset,
                                       const std::string& label_column,
                                       int batch_size);

void AttachTrainingBatcherPrefetchWrappers(
    TrainingBatcherSet& batchers,
    const TrainingConfiguration& config,
    const char* dataset_kind);

RoleBatchers TakeRoleBatchers(TrainingBatcherSet batchers);

} // namespace cyxwiz
