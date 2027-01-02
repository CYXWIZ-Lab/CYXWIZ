#pragma once
#include "loader_sample.h"

#include "data_registry.h"
#include "arrow_dataset.h"
#include "fitted_step.h"
#include "normalize_divisor.h"
#include "role_transform.h"
#include "row_order.h"
#include "token_lengths.h"
#include <cyxwiz/layers/linear_sparse_csr.h>
#include <cyxwiz/tensor.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <exception>
#include <functional>
#include <stdexcept>
#include <optional>
#include <vector>
#include <random>
#include <memory>
#include <string>

namespace cyxwiz {
struct TrainingConfiguration;
namespace sample_trace { struct Facts; }
namespace backward_history { struct BatchReceipt; }

/** Owning, batch-local CSR payload for a first Linear projection. */
struct SparseFeatureBatch {
    size_t rows = 0;
    size_t columns = 0;
    std::vector<int32_t> row_offsets;
    std::vector<int32_t> column_indices;
    std::vector<float> values;

    LinearSparseCsrBatchView View() const noexcept {
        return {
            rows,
            columns,
            values.size(),
            row_offsets.data(),
            column_indices.data(),
            values.data()};
    }
};

struct BatchColumnInspection {
    std::string name;
    std::string source_dtype;
};

struct BatchInspectionMetadata {
    bool available = false;
    size_t row_count = 0;
    size_t feature_column_count = 0;
    size_t label_column_count = 0;
    std::vector<BatchColumnInspection> feature_columns_preview;
    std::vector<BatchColumnInspection> label_columns_preview;
    bool feature_columns_truncated = false;
    bool label_columns_truncated = false;
    bool null_summary_available = false;
    uint64_t inspected_value_count = 0;
    uint64_t feature_null_count = 0;
    uint64_t label_null_count = 0;
};

/**
 * A named part of a batch from a source with several (TOFIX251 251.12, D7):
 * what one pin of the Data Loader gives ("text", "speaker"). Its rows are the
 * batch's rows, in order; which field a graph reads as a model input
 * and which as a target is the graph's (its pins), not the batcher's.
 */
struct BatchField {
    std::string name;
    // Batch-first ([B, ...]), padded at the end to the batch's longest row.
    Tensor values;
    // Int32 [B]: each row's real steps along axis 1. Empty: not padded.
    Tensor lengths;
    // Int32 [B]: a number for what each row holds, equal for the same thing (a
    // picture's file), where a loss asks only that. Empty: compare the values.
    Tensor items{};

    bool HasLengths() const { return !lengths.Shape().empty(); }
    bool HasItems() const { return !items.Shape().empty(); }
};

// The steps a batch of padded rows is given: `longest_row` rounded up to a
// multiple of `multiple`, at most `longest`, the most any batch can need (a set
// whose `longest` is not past `above` has few lengths and is not rounded). A
// device's buffer cache then holds a few sizes. With one per length the cache
// fills the device's memory with buffers no later batch can use, and freeing
// them stalls it for seconds.
inline size_t PaddedBatchSteps(size_t longest_row, size_t longest, size_t multiple, size_t above) {
    if (longest <= above || multiple <= 1) return std::min(longest, longest_row);
    return std::min(longest, (longest_row + multiple - 1) / multiple * multiple);
}

/**
 * A batch of data ready for training: rows (tabular, image, audio, sparse)
 * or token sequences (token tagging, causal LM). One type for every kind
 * (TOFIX242 2.5a, owner Q4): what a step does with it is the run's step
 * kind (training_pass.h), from its label policy.
 */
struct Batch {
    // Rows: [batch_size, ...input_dims] features. Token sequences: the ids
    // [batch, seq] (Int64), or word and POS ids side by side [batch, seq, 2]
    // for a graph whose first layer fuses their embeddings; padded at the end
    // with the pad ids.
    Tensor data;
    // Present only when a sparse feature batch is routed directly into the
    // model's first Linear projection. In that mode data remains empty.
    std::optional<SparseFeatureBatch> sparse_features;
    // Rows: [batch_size] or [batch_size, num_classes] if one-hot. Token
    // sequences: the tag or the next-token id per position [batch, seq]
    // (Int64), the run's ignore_index where there is none (padding).
    Tensor labels;
    size_t size = 0;      // Actual batch size (may be < requested for last batch)
    BatchInspectionMetadata inspection;
    // The dataset row (0-based, in the table the batcher reads) of each row of
    // `data`: one per sample, or per stacked row of a pair / triplet batch
    // (anchors, then positives, then negatives), a tagged sentence's or a
    // token window's row. Every training batcher fills it (TOFIX242 2.1f); a
    // test run keeps them in test_predictions so results join back to the data.
    std::vector<int64_t> row_ids;
    // Token rows padded at the end (TOFIX242 2.5d): the real tokens of each
    // row, int32 [batch_size], counted by the batcher from the ids it holds
    // (token_lengths.h), at least 1. Empty: the data has no padding contract
    // (rows, images, audio, a token table without a tokenizer).
    Tensor lengths;
    // The pass's final batch (TOFIX242 2.1c): set by the batcher that made it,
    // so a wrapper that queues batches (PrefetchBatcher) passes it on as it was
    // when the batch was made.
    bool last = false;
    LoaderSample loader;
    // A source with several named parts (a table's pins) puts each here, with
    // its own lengths, and leaves data, labels and lengths empty. Empty for
    // every other batch, whose one input stays `data`.
    std::vector<BatchField> fields;

    // Preference pairs (DPO): the rejected half of every row, the same shapes
    // and padding as data, labels and lengths. Empty when the batch holds no
    // pairs; a batch never mixes paired and unpaired rows.
    Tensor paired_data;
    Tensor paired_labels;
    Tensor paired_lengths;
    // Travels with the produced batch through prefetch, never keyed just by a row id.
    std::shared_ptr<backward_history::BatchReceipt> trace;

    bool IsValid() const { return size > 0; }
    bool HasPair() const { return !paired_data.Shape().empty(); }
    bool HasFields() const { return !fields.empty(); }
    // The field named `name`, or null.
    const BatchField* FindField(const std::string& name) const {
        for (const auto& field : fields)
            if (field.name == name) return &field;
        return nullptr;
    }
    bool HasLengths() const { return !lengths.Shape().empty(); }
    bool HasSparseFeatures() const {
        return sparse_features.has_value();
    }
};

// The tensor holds values: a shape with no 0 in it. A default Tensor has no
// shape, and NumElements() counts 1 for it (an empty product), so a
// NumElements() == 0 test takes it for data (TOFIX251 251.13).
inline bool TensorHasValues(const Tensor& tensor) {
    return !tensor.Shape().empty() && tensor.NumElements() > 0;
}

// "[4, 412, 40]"
inline std::string TensorShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

// "Float32 [4, 412, 40]"
inline std::string TensorText(const Tensor& tensor) {
    const char* type = "Float32";
    switch (tensor.GetDataType()) {
        case DataType::Float32: type = "Float32"; break;
        case DataType::Float64: type = "Float64"; break;
        case DataType::Int32: type = "Int32"; break;
        case DataType::Int64: type = "Int64"; break;
        case DataType::UInt8: type = "UInt8"; break;
    }
    return std::string(type) + " " + TensorShapeText(tensor.Shape());
}

// What a batch holds, for a message about it (TOFIX251 251.13, the named
// error): each named part in the batch's order, "text Int64 [4, 37],
// speaker Int64 [4], audio Float32 [4, 412, 40]"; a batch of one input
// "data Float32 [32, 98, 40], labels Int64 [32]" (no labels: none named).
inline std::string BatchShapesText(const Batch& batch) {
    std::string text;
    const auto add = [&text](const std::string& name, const std::string& what) {
        text += (text.empty() ? "" : ", ") + name + " " + what;
    };
    if (batch.HasFields()) {
        for (const BatchField& field : batch.fields) add(field.name, TensorText(field.values));
        return text;
    }
    if (batch.HasSparseFeatures())
        add("data", "sparse " + TensorShapeText({batch.sparse_features->rows, batch.sparse_features->columns}));
    else
        add("data", TensorText(batch.data));
    if (!batch.labels.Shape().empty()) add("labels", TensorText(batch.labels));
    return text;
}

/**
 * IBatcher - Abstract interface shared by every training batcher.
 *
 * Training code (TrainingExecutor::RunTrainingEpoch, RunValidation) holds
 * IBatcher references instead of concrete batcher types, so it can drive
 * the in-memory Arrow path (ArrowDatasetBatcher), the disk-backed Parquet
 * path (ParquetArrowBatcher), images, audio and token sequences
 * (SequenceBatcher, ParquetSequenceBatcher) without branching per batch.
 *
 * Implementations must be safe to call GetNextBatch repeatedly until it
 * returns an invalid (size=0) Batch, at which point Reset starts a new
 * epoch. IsEpochComplete should become true after the last batch has
 * been consumed, and that batch carries `last`.
 *
 * The run's role transform (role_transform.h: the target form, the
 * Normalize node, the excluded columns, the label policy) is put on every
 * batcher by SetRoleTransform, before its first batch (TOFIX242 2.4d).
 */
// Which phase the batcher is currently iterating. Image/audio batchers
// use a single instance for both train and val (same underlying dataset);
// SetPhase flips between the index sets without reconstructing. Text now
// also uses a dedicated Test phase so held-out evaluation can reuse the
// same dataset entry after training.
// Arrow/Parquet batchers ignore this since they already instantiate
// separate train vs val batchers.
enum class BatcherPhase { Train, Val, Test };

// The role a batcher's part is called in messages.
inline const char* BatcherPhaseName(BatcherPhase phase) {
    return phase == BatcherPhase::Val ? "Validation" : phase == BatcherPhase::Test ? "Test" : "Train";
}

// The Train part's per-channel moments (IBatcher::MeasureTrainChannels).
struct TrainChannelMoments {
    std::vector<double> mean, std_dev;
    size_t items = 0;  // the Train items measured
    size_t total = 0;  // the items of every part
};

class IBatcher {
    size_t trace_rows_ = 0;
protected:
    bool TakeTrace(size_t rows) noexcept {
        if (!trace_rows_ || !rows) return false;
        trace_rows_ -= std::min(rows, trace_rows_);
        return rows <= 65536;
    }
public:
    // Only after Reset, before starting the producer.
    void TracePrefix(size_t rows) noexcept { trace_rows_ = std::min<size_t>(rows, 128); }
    virtual ~IBatcher() = default;

    virtual Batch GetNextBatch() = 0;
    virtual void Reset() = 0;
    // Starts a training epoch (TOFIX242 2.1a): the role's items back in their
    // canonical order, then ordered and drawn from `seed` alone (the shuffle,
    // class balancing, augmentation, metric picks), the cursor at the start.
    // True: the epoch is a function of `seed`, so a run resumed at this epoch
    // replays it (TOFIX118 P4e). The default cannot: it starts a pass as
    // Reset() does and says false. Reset() itself starts an evaluation pass.
    virtual bool BeginEpoch(uint64_t /*seed*/) {
        Reset();
        return false;
    }
    virtual bool IsEpochComplete() const = 0;
    virtual size_t GetNumBatches() const = 0;
    virtual size_t GetNumSamples() const = 0;
    // Pass over the next `batches` batches of this epoch, up to its end (a
    // run resumed inside an epoch continues where its checkpoint was taken,
    // TOFIX242 2.6e). By default they are read and discarded, so every draw
    // they make (augmentation, balancing, metric picks) is consumed as in the
    // uninterrupted epoch; a batcher whose batches draw nothing, or draw only
    // what is keyed by the epoch and the row (audio's windows and
    // augmentation), moves its cursor instead.
    virtual void SkipBatches(size_t batches) {
        for (size_t i = 0; i < batches && !IsEpochComplete(); ++i) {
            if (!GetNextBatch().IsValid()) break;
        }
    }

    // The run's role transform (role_transform.h), once, before the first
    // batch: how the batcher's targets are formed and its features
    // normalised. A batcher that reads a label refuses its first batch
    // without one.
    virtual void SetRoleTransform(const RoleTransform& transform) = 0;
    // The role transform the batcher reads with (SetRoleTransform's), or
    // null: none set, or a batcher that takes none (token windows). A run's
    // checkpoint keeps its Train role's (TOFIX242 2.6b).
    virtual const RoleTransform* GetRoleTransform() const { return nullptr; }
    // The steps its role transform fits on the Train rows (fitted_step.h:
    // Normalize's per-bin statistics of audio features), after
    // SetRoleTransform and before the first batch: `given`'s where it holds
    // them (a checkpoint's, or the Train batcher's for a wired Validation or
    // Test set), else fitted on this batcher's Train part when `may_fit`;
    // returns the steps it reads with. Throws when a step it needs is neither
    // given nor may be fitted (Run Test of a model whose statistics were not
    // kept). `stopped`, when set, is asked between the chunks of a fit; a
    // true answer ends it with an exception. The default fits nothing.
    virtual std::vector<FittedStep> PrepareFittedSteps(const std::vector<FittedStep>& /*given*/, bool /*may_fit*/,
                                                       const std::function<bool()>& /*stopped*/ = {}) {
        return {};
    }
    // What the batcher reads, made before its first batch on the calling
    // thread's device (the prepared audio set: the recordings decoded and
    // their features computed once, or opened from the project's cache).
    // `stopped`, when set, is asked as it goes; a true answer ends it with an
    // exception. A batcher whose first batch comes first makes it then. The
    // default has nothing to make.
    virtual void PrepareData(const std::function<bool()>& /*stopped*/ = {}) {}
    // After PrepareFittedSteps: into `config`, whose record a checkpoint keeps,
    // what a run finds in its data and Compile may not have known (the rate and
    // the lengths of sounds that were not read yet). The default finds nothing.
    virtual void TellRun(TrainingConfiguration& /*config*/) const {}
    virtual void SetFlatten(bool flatten) = 0;
    virtual void SetBatchInspectionEnabled(bool /*enable*/) {}
    virtual void SetDropLast(bool /*drop_last*/) {}
    virtual void SetSparseFeatureOutput(bool /*enable*/) {}

    // Switch between train/val/test index sets. Default: no-op (batchers
    // that already have a separate validation instance don't need this).
    // The caller should call Reset() afterwards to pick up the new phase's
    // epoch order. Image/audio batchers override this.
    virtual void SetPhase(BatcherPhase /*phase*/) {}
    // Whether this batcher holds the phase's items (a token batcher holds
    // Train, Validation and, when the split made one, Test). The default is
    // what the token batchers answered without a split: Train and Validation.
    virtual bool HasPhase(BatcherPhase phase) const {
        return phase != BatcherPhase::Test;
    }

    // The items with these numbers in the source data (rows of the dataset or
    // of its index table, the numbers Data Studio and the Studio Debugger
    // show), prepared the way validation sees them: fixed steps, Normalize and
    // the label form, no random augmentation; whatever the phase (TOFIX178
    // 6.0b, Local Debug's picked sample). nullopt: this batcher cannot reach
    // items by number. A number outside the data throws.
    virtual std::optional<Batch> GetSourceSamples(const std::vector<size_t>& /*indices*/) { return std::nullopt; }
    // The current phase's items by those numbers, in the order an evaluation
    // pass reads them, for a pass that reads some of them only (Pair Metrics
    // over a part larger than it compares) or the Train part without its
    // augmentation (Embedding Output); nullopt: not reached by number.
    virtual std::optional<std::vector<size_t>> PhaseItems() const { return std::nullopt; }
    // How many items the source holds (every part of the split), the numbers
    // GetSourceSamples takes are below it; 0 when the batcher cannot tell.
    virtual size_t SourceSampleCount() const { return 0; }
    // The Data Split part an item falls in; nullopt when it is in none (left
    // out, e.g. by a Quality node) or the batcher cannot tell.
    virtual std::optional<BatcherPhase> SourceSamplePart(size_t /*index*/) const { return std::nullopt; }
    // What the item is called in its source ("cat.10599.jpg"); empty when
    // items have no name (table rows) or the batcher cannot tell.
    virtual std::string SourceSampleName(size_t /*index*/) const { return {}; }
    // The classes in label order, when the batcher knows them.
    virtual std::vector<std::string> ClassNames() const { return {}; }
    // A column's values at source rows (Batch::row_ids) as text, a missing
    // value empty (TOFIX269 269.1: a C-index's strata). False, with `error`,
    // when the batcher cannot read its table's columns by row or the table
    // has no such column.
    virtual bool ColumnTextAtRows(const std::string& /*column*/, const std::vector<int64_t>& /*rows*/,
                                  std::vector<std::string>& /*values*/, std::string& error) const {
        error = "this data is not read from a table by row";
        return false;
    }
    // The same as numbers, NaN when missing or not a number (a time-to-event
    // target's times in float64 for the C-index, and its up-front check).
    virtual bool ColumnNumbersAtRows(const std::string& /*column*/, const std::vector<int64_t>& /*rows*/,
                                     std::vector<double>& /*values*/, std::string& error) const {
        error = "this data is not read from a table by row";
        return false;
    }
    // Which source rows are the same item by a named part (TOFIX222: the texts
    // of recordings): a number for each of `rows` (Batch::row_ids), equal
    // for rows whose values of `part` are equal, as a Matching Pairs Loss
    // compares them in a batch. False, with `error`, when the batcher does not
    // number that part or knows no such row.
    virtual bool ItemNumbersAtRows(const std::string& /*part*/, const std::vector<int64_t>& /*rows*/,
                                   std::vector<int32_t>& /*items*/, std::string& error) const {
        error = "this data does not say which rows are the same item";
        return false;
    }
    // This batcher's part of the split, before balancing or shuffling, a
    // piece at a time (a table in memory at once, a Parquet file a row group
    // at a time): `visit` gets the piece's `columns` (in that order) and the
    // part's rows within them, and returns false with `error` to stop.
    // False, with `error`, when the batcher does not read a table by row or a
    // column is missing (a time-to-event target's up-front check).
    using PartColumnsVisitor = std::function<bool(const std::vector<std::shared_ptr<arrow::ChunkedArray>>& columns,
                                                  const std::vector<int64_t>& rows, std::string& error)>;
    virtual bool VisitPartColumns(const std::vector<std::string>& /*columns*/, const PartColumnsVisitor& /*visit*/,
                                  std::string& error) const {
        error = "this data is not read from a table by row";
        return false;
    }

    // Normalize from the training rows (TOFIX253 Part B, normalize_from_training.h).
    // The numbers (as GetSourceSamples takes them) of the Train part's items,
    // before any class-balanced resampling; nullopt when this batcher serves
    // no Train part or cannot tell.
    virtual std::optional<std::vector<size_t>> TrainSourceItems() const { return std::nullopt; }
    // Per-channel mean and std of the Train part as Normalize receives it,
    // when this batcher measures them itself (images, from their prepared
    // pixels); nullopt: measure from TrainSourceItems.
    virtual std::optional<TrainChannelMoments> MeasureTrainChannels() const { return std::nullopt; }
    // What its items are called, plural: "rows", "images", "clips".
    virtual std::string SourceItemWord() const { return "rows"; }
    // The feature columns its rows carry, in batch order (a table's; Normalize
    // Each column names its values by them); empty when the items are not
    // rows of named columns.
    virtual std::vector<std::string> FeatureColumnNames() const { return {}; }
};

// `count` items spread evenly over `total` items from `index` (Top images,
// TOFIX178 6.3e): how many fit and the step between them (every step-th
// item; 1 when they are consecutive).
struct ItemSpread {
    size_t count = 0;
    size_t stride = 1;
};
inline ItemSpread SpreadItems(size_t total, size_t index, size_t count) {
    if (index >= total || count == 0) return {0, 1};
    const size_t available = total - index;
    ItemSpread spread;
    spread.count = std::min(count, available);
    spread.stride = std::max<size_t>(1, available / spread.count);
    return spread;
}

// Items index, index + stride, ... (count of them) by number as one batch
// (GetSourceSamples), or the item at `index` alone when the data ends before
// them; `taken` gets how many. nullopt: the batcher cannot reach items by
// number. An `index` outside the data throws.
inline std::optional<Batch> GetSourceSampleRange(IBatcher& batcher, size_t index, size_t count,
                                                 size_t* taken = nullptr, size_t stride = 1) {
    if (taken) *taken = 0;
    stride = std::max<size_t>(1, stride);
    count = std::max<size_t>(1, count);
    const size_t total = batcher.SourceSampleCount();
    // Only a short source warrants a single item. Never turn an in-range
    // read or decode error into a successful but different request.
    if (total != 0) {
        if (index >= total || count - 1 > (total - 1 - index) / stride) count = 1;
    } else if (count - 1 > ((std::numeric_limits<size_t>::max)() - index) / stride) {
        throw std::out_of_range("source sample range exceeds the index limit");
    }
    std::vector<size_t> indices;
    indices.reserve(count);
    for (size_t i = 0; i < count; ++i) indices.push_back(index + i * stride);
    auto batch = batcher.GetSourceSamples(indices);
    if (batch && taken) *taken = indices.size();
    return batch;
}

/**
 * ArrowDatasetBatcher - Batched iteration over Arrow datasets
 *
 * Rows of an ArrowDataset (columnar data) for Data Studio pipelines.
 */
class ArrowDatasetBatcher : public IBatcher {
public:
    /**
     * Create a batcher for Arrow dataset
     * @param dataset ArrowDataset containing data
     * @param label_column Name of the label column (empty for unsupervised)
     * @param batch_size Number of samples per batch
     * @param shuffle Whether to shuffle samples each epoch
     * @param train_split Fraction of data for training (0.8 = 80% train)
     * @param is_training Whether this is a training batcher (affects split)
     */
    ArrowDatasetBatcher(
        std::shared_ptr<class ArrowDataset> dataset,
        const std::string& label_column,
        size_t batch_size,
        bool shuffle = true,
        float train_split = 0.8f,
        bool is_training = true,
        // Phase 4 Time-Series: if `partition_column` is non-empty, the
        // batcher filters rows where that column (int8) equals
        // `partition_value` and builds its index set from those rows
        // only — bypassing the train_split first-N% slicing entirely.
        // partition_value: 0=train, 1=val, 2=test. Legacy callers omit
        // these args and keep chronological first-N% slicing unchanged.
        const std::string& partition_column = "",
        int partition_value = 0,
        int num_workers = 0,
        BatcherPhase split_phase = BatcherPhase::Train,
        float val_split = 0.0f,
        uint32_t seed = 42,
        bool balance_classes = false,
        const std::string& balance_mode = "none",
        const std::string& balance_target = "max",
        uint32_t balance_seed = 42,
        // The run's label policy (label_policy.h, TOFIX242 2.4b): every
        // label cell becomes its class through it (a text label too, which
        // needs one). Null: a number label read as a whole class number.
        std::shared_ptr<const LabelPolicy> label_policy = nullptr
    );
    // The order reads the part's rows in place.
    ArrowDatasetBatcher(const ArrowDatasetBatcher&) = delete;
    ArrowDatasetBatcher& operator=(const ArrowDatasetBatcher&) = delete;

    // Everything the Data Loader says of this part (LoaderRowOrder, HeldOutOrder),
    // in place of what the constructor was given: the batch size, the shuffle,
    // the balancing and their seeds. After SetRoleTransform, which says whether
    // the label is a class. The draws start again. Throws as RowOrder::SetRows.
    void SetLoader(const RowOrderSettings& settings);

    // The feature columns read, in order: the trained model's inputs by name
    // (their count is the input width).
    std::vector<std::string> FeatureColumnNames() const override;

    // IBatcher interface
    Batch GetNextBatch() override;
    void Reset() override {
        order_.BeginEpoch();
        next_batch_ = 0;
    }
    bool BeginEpoch(uint64_t seed) override {
        order_.BeginEpoch(seed);
        next_batch_ = 0;
        return true;
    }
    bool IsEpochComplete() const override { return next_batch_ >= order_.Batches(); }
    size_t GetNumBatches() const override { return order_.Batches(); }
    // The rows an epoch reads, each as often as balancing or a weight gives it.
    size_t GetNumSamples() const override { return order_.Rows(); }
    // The cursor moves: the order knows any batch by its number, and a batch
    // draws nothing.
    void SkipBatches(size_t batches) override;
    // Rows of the table by number, as validation sees them (TOFIX178 6.0b).
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    size_t SourceSampleCount() const override;
    bool ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows,
                          std::vector<std::string>& values, std::string& error) const override;
    bool ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows,
                             std::vector<double>& values, std::string& error) const override;
    bool VisitPartColumns(const std::vector<std::string>& columns, const PartColumnsVisitor& visit,
                          std::string& error) const override;
    // This batcher's part when the row is in it (it holds one part).
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override;
    std::optional<std::vector<size_t>> TrainSourceItems() const override;

    // The role transform: the target form (a continuous target's ordered
    // columns, <label>, <label>_1 ..., taken out of the features), the
    // excluded columns (the Data Input's ID, Group, Weight, Ignore ... roles;
    // names not in the schema are ignored, the label is never removed) and
    // Normalize. Its label policy must be the one the batcher was made with.
    // Throws when a continuous target's column is missing.
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return role_transform_ ? &*role_transform_ : nullptr; }
    // The classes in label order (TOFIX242 2.4e, L5): the label policy's
    // (texts, renumbered numbers), else the names a label column of class
    // numbers carries (a Text Tokenizer's); none for a continuous target.
    std::vector<std::string> ClassNames() const override;
    void SetFlatten(bool flatten) override { flatten_ = flatten; }
    void SetDropLast(bool drop_last) override { order_.SetDropLast(drop_last); }
    // The feature columns a batch holds (the model's input width).
    size_t FeatureCount() const { return num_features_; }
    // Original split membership, before class balancing repeats or drops rows.
    size_t PartitionRowCount() const { return part_rows_.size(); }
    bool SharesSource(const ArrowDatasetBatcher& other) const { return dataset_ == other.dataset_; }
    void DescribePartition(sample_trace::Facts& facts, bool whole_classes = false,
                           const std::vector<double>& requested = {}) const;

    void SetBatchInspectionEnabled(bool enable) override {
        batch_inspection_enabled_ = enable;
    }
    // Keep the converted features on the device for the run when they fit
    // (default). Off prepares every batch on the host (tests compare the two).
    void SetDeviceResidentFeatures(bool enable) {
        device_resident_features_ = enable;
        DropResidentFeatures();
    }

private:
    // The continuous target's `width` ordered columns, the label and
    // <label>_1 ...; a time-to-event target's two, the label (the time) and
    // `event_column`: none is a feature. Throws when one is missing.
    void SetTargetColumns(size_t width, const std::string& event_column);
    void ExcludeColumns(const std::vector<std::string>& names);
    Batch AssembleBatch(std::vector<int64_t> rows);
    // The label's cells are classes (a class's number or text, not a value).
    bool LabelIsClass() const;
    // Throws when a feature or label column holds missing values (null, or
    // NaN in a float column): training refuses them unless a step resolved
    // them first (TOFIX223 0.3, owner decision D4). Checked once per batcher.
    void RefuseMissingValues(const std::shared_ptr<arrow::Table>& table) const;
    mutable bool missing_values_checked_ = false;

    std::shared_ptr<class ArrowDataset> dataset_;
    std::string label_column_;
    std::shared_ptr<const LabelPolicy> label_policy_;
    std::optional<RoleTransform> role_transform_;  // SetRoleTransform's
    int num_workers_ = 0;
    std::string partition_column_;   // Phase 4: time-series partition col name, "" = legacy slicing
    int partition_value_ = 0;        // which partition this batcher iterates (0=train, 1=val, 2=test)
    BatcherPhase split_phase_ = BatcherPhase::Train;

    std::vector<size_t> part_rows_;  // this part's rows of the table, in file order
    RowOrder order_;
    size_t next_batch_ = 0;

    // Feature and label column indices
    std::vector<int> feature_cols_;
    int label_col_idx_ = -1;
    std::vector<int> label_col_indices_;
    std::vector<std::string> excluded_columns_;  // kept out by their roles (ExcludeColumns)
    size_t num_features_ = 0;

    // Preprocessing: Normalize, one pair or one per feature column.
    TableNormalize normalize_;
    // The role transform's target form (unset: no transform yet) and its
    // one-hot width and target transform (offsets / scales per column).
    std::optional<TargetForm> target_form_;
    size_t num_classes_ = 0;
    std::vector<double> target_offsets_;
    std::vector<double> target_scales_;
    bool flatten_ = true;
    bool batch_inspection_enabled_ = false;

    // Device-resident features (TOFIX178 S0-b): this batcher's rows converted
    // and normalised once per run and kept on the device when they fit its
    // budget; a batch is then a lookup of its rows there.
    bool device_resident_features_ = true;
    bool resident_tried_ = false;
    Tensor resident_features_;                 // [rows, features] float32, normalised
    std::vector<float> resident_host_;         // the same rows in memory on ArrayFire's CPU backend
    std::vector<int32_t> resident_position_;   // dataset row -> row in resident_features_, -1 if absent
    std::vector<int32_t> resident_lengths_;    // the resident rows' token lengths (token_lengths_ active)
    // The run's token padding on a Text Tokenizer's table (TOFIX242 2.5d).
    TokenRowLengths token_lengths_;

    void InitializeColumns();
    // feature_cols_ from the one selection (NumericBatchFeatureColumns): the
    // labels, the partition column and the excluded columns out.
    void SelectFeatureColumns();
    void GatherFeatures(const std::shared_ptr<arrow::Table>& table, const int64_t* rows, size_t count,
                        float* out, LoaderSample& sample) const;
    void NormalizeInPlace(std::vector<float>& values) const;
    bool PrepareResidentFeatures(const std::shared_ptr<arrow::Table>& table, LoaderSample& sample);
    void DropResidentFeatures();
};

} // namespace cyxwiz
