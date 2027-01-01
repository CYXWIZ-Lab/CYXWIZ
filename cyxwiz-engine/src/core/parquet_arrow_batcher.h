#pragma once

#include "parquet_backed_dataset.h"
#include "dataset_batcher.h"
#include "label_policy.h"
#include "row_order.h"

#include <cyxwiz/tensor.h>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

// Which split each row of a table on disk belongs to (0 train, 1 validation,
// 2 test), one byte per row in file order (TOFIX154), by the in-memory
// split's rule (split_partitioning.h): each class's share (one class when not
// stratified), in file order or drawn by `seed` when the split shuffles.
struct ParquetRowSplit {
    std::vector<uint8_t> bucket;        // per row, file order
    std::vector<int64_t> group_offset;  // first row of each row group
    std::array<size_t, 3> counts{};     // rows per split
    std::array<uint64_t, 3> classes{};  // whole classes apart: classes per split
};

// ratios: train, validation, test. The rows split by the shared rule
// (split_partitioning.h), in file order or a seeded draw when `shuffle` (the
// split's own Shuffle, not the Data Loader's), one class or, stratified, each
// class: two passes over the column a row group at a time, one to count each
// class, one to give each row a split from what its class still needs.
// `quantile_bins`: a continuous target, stratified by its quantile bins
// (split_partitioning.h QuantileBins; one more pass reads the bin edges), as
// in memory. `whole_classes`: each class of `stratify_column` whole in one
// split (AssignGroupParts), as in memory. `missing_is_group`: rows with no
// value, or NaN, are a bin of their own (SplitPartitionOptions). Null with
// `error` set when the column cannot be read, or the classes are fewer than the
// splits asked for.
std::shared_ptr<const ParquetRowSplit> BuildParquetRowSplit(const ParquetBackedDataset& dataset,
                                                            const std::string& stratify_column,
                                                            const std::array<double, 3>& ratios,
                                                            bool shuffle, uint32_t seed,
                                                            std::string& error, bool quantile_bins = false,
                                                            bool whole_classes = false, bool missing_is_group = false);

// The split that keeps the rows of one value of `group_column` in one part, as
// in memory (split_partitioning.h GroupedSplitOfColumn): two passes over the
// column, a row group at a time. `classes` holds the groups in each part. Null
// with `error` set when the column cannot be read, has an empty cell, or has
// fewer values than the parts asked for.
std::shared_ptr<const ParquetRowSplit> BuildParquetGroupSplit(const ParquetBackedDataset& dataset, const std::string& group_column,
                                                              const std::array<double, 3>& ratios, bool shuffle, uint32_t seed,
                                                              std::string& error);

// Why parts of whole classes of `label_column` would part the rows of one value
// of `group_column`; empty when each value has rows of one class.
std::string GroupsAcrossClasses(const ParquetBackedDataset& dataset, const std::string& label_column, const std::string& group_column);
// Why the marks of a file (ParquetRowSplitFromPartition) part the rows of one
// value of `group_column`; empty when they do not, or the file has no such column.
std::string MarksPartGroups(const ParquetBackedDataset& dataset, const std::string& group_column, const ParquetRowSplit& marks);

// The split of a file the pipeline run marked: each row's partition as its
// "__partition__" column holds it (split_partitioning.h; the steps before the
// Data Split learned from those Train rows), read once, a row group at a
// time. Null with `error` set when the column cannot be read or holds
// something other than 0, 1 or 2.
std::shared_ptr<const ParquetRowSplit> ParquetRowSplitFromPartition(const ParquetBackedDataset& dataset,
                                                                    std::string& error);

/**
 * ParquetArrowBatcher - Training batcher for disk-backed Parquet datasets.
 *
 * Mirrors the shape of ArrowDatasetBatcher (same Batch struct, same
 * lifecycle methods) but reads data lazily from a ParquetBackedDataset
 * one row group at a time instead of holding the whole table in RAM.
 *
 * Row group strategy:
 *   - With a ParquetRowSplit (SetRowSplit), every row group is read and
 *     only this split's rows are served: an exact row-level split, per
 *     class when stratified (TOFIX154).
 *   - Without one, row groups are partitioned between train and val splits
 *     by index (first train_split fraction -> train, remainder -> val).
 *   - Shuffling (TOFIX242 2.1d, TAB-05): each epoch orders the row groups
 *     from its seed and keeps a window of them resident (ShuffleWindowParts:
 *     a quarter of the data budget, at least 4). Every row of a batch is
 *     drawn at random from all the rows left in the window, and a drained
 *     group is replaced by the next in the epoch's order, so a file sorted by
 *     class still gives mixed batches and every row is served once an epoch.
 *     Without shuffle one group is resident and the rows come in file order.
 *
 * Output matches ArrowDatasetBatcher: float32 feature batches,
 * int-as-float labels (or one-hot if enabled). The per-cell type dispatch
 * for converting Parquet columns to float is currently duplicated from
 * ArrowDatasetBatcher; a shared helper is a follow-up.
 */
class ParquetArrowBatcher : public IBatcher {
public:
    /**
     * @param dataset         Parquet-backed dataset to iterate over.
     * @param label_column    Name of the label column in the dataset schema.
     * @param batch_size      Samples per batch.
     * @param shuffle         Draw each epoch's rows at random from a window of row groups.
     * @param train_split     Fraction (0..1) of row groups assigned to the train split.
     * @param is_training     True for train batcher, false for val batcher.
     *                        Determines which row group range this batcher iterates.
     */
    ParquetArrowBatcher(std::shared_ptr<ParquetBackedDataset> dataset,
                        const std::string& label_column,
                        size_t batch_size,
                        bool shuffle = true,
                        float train_split = 0.8f,
                        bool is_training = true,
                        const std::string& partition_column = "",
                        int partition_value = 0,
                        int num_workers = 0,
                        BatcherPhase split_phase = BatcherPhase::Train,
                        float val_split = 0.0f,
                        uint32_t seed = 42,
                        std::shared_ptr<const LabelPolicy> label_policy = nullptr);

    // The feature columns read, in order (as ArrowDatasetBatcher's).
    std::vector<std::string> FeatureColumnNames() const override;

    // IBatcher interface
    Batch GetNextBatch() override;
    void SkipBatches(size_t batches) override;
    void Reset() override;
    bool BeginEpoch(uint64_t seed) override {
        pending_epoch_seed_ = seed;
        Reset();
        return true;
    }
    // What the Data Loader says of this part, after the split and the role
    // transform, as ArrowDatasetBatcher::SetLoader takes it. What each setting
    // does without the whole file in memory:
    //   Rows to use: the rows of the same table in memory (RowOrder); their row
    //     groups alone are read, once when the rows fit a quarter of the data budget.
    //   Class balancing, the Weight column: how often a row comes is drawn as
    //     its row group is read (SetClassBalancing, WeighGroupRows).
    //   Views of a row, batches an epoch, the batch size to validate: as there.
    //   Rows per class (rows of the whole table in each batch) and Count by
    //     Length (its rows are read without one) are refused.
    void SetLoader(const RowOrderSettings& settings);
    bool IsEpochComplete() const override;
    size_t GetNumBatches() const override;
    size_t GetNumSamples() const override { return num_samples_; }  // of one round of the rows
    // Rows of the file by number, as validation sees them (TOFIX178 6.0b):
    // each read from its row group.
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
    bool SharesSource(const ParquetArrowBatcher& other) const {
        return dataset_ && dataset_ == other.dataset_;
    }
    const ParquetRowSplit* RowSplit() const { return row_split_.get(); }
    // Not with a partition column (its values are not read here).
    std::optional<std::vector<size_t>> TrainSourceItems() const override;

    // The role transform, as ArrowDatasetBatcher takes it: the target form
    // (a continuous target's ordered columns), the excluded columns and
    // Normalize. Its label policy must be the one the batcher was made with.
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return role_transform_ ? &*role_transform_ : nullptr; }
    // The classes in label order, as ArrowDatasetBatcher names them.
    std::vector<std::string> ClassNames() const override;
    void SetFlatten(bool flatten) override { flatten_ = flatten; }
    void SetDropLast(bool drop_last) override { drop_last_ = drop_last && !one_batch_; }
    // Serve only this batcher's split of `split` (its phase); recounts and
    // restarts the epoch.
    void SetRowSplit(std::shared_ptr<const ParquetRowSplit> split);
    // Class balancing of the train split (TOFIX157 A3), by the in-memory
    // batcher's rules: mode oversample, undersample or weighted_sampler;
    // target min, median, a number or (default) the largest class
    // (BalanceTargetCount). No list of rows is kept: a pass over the label
    // column counts each class, and each epoch, as a row group is read, every
    // row is served as many times as a seeded draw gives it (each class gets
    // exactly its target, the rows chosen at random). Val and test batchers,
    // and fewer than two classes, are not balanced.
    void SetClassBalancing(const std::string& mode, const std::string& target, uint32_t seed);

private:
    Batch ReadBatch(bool skip);
    // Configuration
    std::shared_ptr<ParquetBackedDataset> dataset_;
    std::string label_column_;
    size_t batch_size_;
    bool shuffle_;
    bool is_training_;
    bool drop_last_ = false;
    int num_workers_ = 0;
    float train_split_;
    float val_split_ = 0.0f;
    BatcherPhase split_phase_ = BatcherPhase::Train;
    std::string partition_column_;
    int partition_value_ = 0;
    std::shared_ptr<const ParquetRowSplit> row_split_;

    // Column layout (populated by InitializeColumns at construction)
    std::vector<int> feature_cols_;   // column indices that carry feature data
    // Missing values refused once, from the file's statistics (TOFIX223 0.3).
    void RefuseMissingValues() const;
    mutable bool missing_values_checked_ = false;
    int label_col_idx_ = -1;          // column index of the label column, -1 = none
    std::vector<int> label_col_indices_;  // ordered regression target columns
    std::vector<std::string> excluded_columns_;  // kept out by their roles (ExcludeColumns)
    size_t num_features_ = 0;
    // feature_cols_ from the one selection (NumericBatchFeatureColumns): the
    // labels, the partition column and the excluded columns out.
    void SelectFeatureColumns();

    // Row group assignment: which row groups this batcher is allowed to read
    std::vector<int> assigned_row_groups_;

    // Shuffled order of row groups for this epoch (same contents as
    // assigned_row_groups_, possibly permuted).
    std::vector<int> epoch_group_order_;

    // Current position within the epoch
    size_t current_group_position_ = 0;  // next group of epoch_group_order_ to load
    // A row group in the shuffle window: its rows of this split, in a seeded
    // order, and the next one to serve.
    struct ResidentGroup {
        std::shared_ptr<arrow::Table> table;
        int64_t first_row = 0;     // the file row of the table's row 0
        std::shared_ptr<const std::vector<int64_t>> file_rows;  // or each row's, of rows kept (KeptRows)
        std::vector<size_t> rows;  // local rows, in serving order
        size_t cursor = 0;
        size_t Left() const { return rows.size() - cursor; }
        int64_t FileRow(size_t local) const { return file_rows ? (*file_rows)[local] : first_row + static_cast<int64_t>(local); }
    };
    std::vector<ResidentGroup> window_;
    size_t window_rows_left_ = 0;
    size_t window_groups_ = 1;  // groups kept resident (1 without shuffle)
    bool window_logged_ = false;

    // Stats
    size_t part_rows_ = 0;      // rows of this split
    size_t num_samples_ = 0;    // rows a round serves: those used, balanced
    size_t samples_served_ = 0; // rows served so far this round
    size_t rows_before_ = 0;    // rows served by this epoch's rounds before

    // What SetLoader set.
    bool one_batch_ = false;  // Rows to use: One batch, which Drop last does not leave out
    size_t views_ = 1;
    size_t batches_per_epoch_ = 0;  // 0: one round
    size_t batches_served_ = 0;     // this epoch
    std::vector<bool> used_;        // Rows to use: by file row; empty: all
    std::vector<int> read_groups_;  // the assigned groups that hold a row used
    // The rows used of a group read before, kept when all of them fit.
    struct KeptRows {
        std::shared_ptr<arrow::Table> table;
        std::shared_ptr<const std::vector<int64_t>> file_rows;
    };
    bool keeps_rows_ = false;
    std::unordered_map<int, KeptRows> kept_;
    // The Weight column: over the rows used, their sum and how many are above
    // 0, and what is left of both, and of the draws, in this round.
    std::string weight_column_;
    double weight_sum_ = 0.0, weight_left_ = 0.0;
    uint64_t weighed_rows_ = 0, weighed_rows_left_ = 0, draws_left_ = 0;

    // Preprocessing state (same semantics as ArrowDatasetBatcher)
    TableNormalize normalize_;
    // The role transform's target form (unset: no transform yet), one-hot
    // width and target transform.
    std::optional<TargetForm> target_form_;
    size_t num_classes_ = 0;
    std::vector<double> target_offsets_;
    std::vector<double> target_scales_;
    bool flatten_ = true;
    // The run's token padding on a Text Tokenizer's table (TOFIX242 2.5d).
    TokenRowLengths token_lengths_;

    std::mt19937 rng_;
    std::optional<uint64_t> pending_epoch_seed_;  // BeginEpoch's seed, for its Reset

    // Class balancing (SetClassBalancing). Per class: its rows in this
    // split, and this epoch's draw state.
    struct BalanceClass {
        uint64_t rows = 0;        // rows of the class in this split
        uint64_t rows_left = 0;   // not yet read this epoch
        uint64_t base = 0;        // copies every row gets (oversample)
        uint64_t extra_left = 0;  // one more copy for this many of the rows left (draws, weighted_sampler)
    };
    bool balancing_ = false;
    std::string balance_mode_;
    std::string balance_target_;
    uint32_t balance_seed_ = 0;
    std::unordered_map<std::string, uint32_t> balance_ids_;  // label value -> class
    std::vector<BalanceClass> balance_classes_;
    std::mt19937_64 balance_rng_;
    void FillRows(const arrow::Table& table, const int64_t* rows, size_t n, size_t dst,
                  std::vector<float>& batch_data, std::vector<int>& batch_labels,
                  std::vector<float>& batch_labels_float, LoaderSample* sample = nullptr) const;
    void FinishBatch(Batch& batch, size_t rows_filled, std::vector<float>& batch_data,
                     const std::vector<int>& batch_labels, std::vector<float>& batch_labels_float) const;
    bool CountBalanceClasses();        // false: fewer than two classes, or the labels cannot be read
    void StartBalancedEpoch();         // this epoch's draw; sets num_samples_
    void BalanceGroupRows(ResidentGroup& group);  // repeats the group's rows by the draw

    // Helpers
    void InitializeColumns();
    // The continuous target's `width` ordered columns (the label,
    // <label>_1 ...), or a time-to-event target's two (the label, the time,
    // and `event_column`), none a feature; throws when one is missing.
    void SetTargetColumns(size_t width, const std::string& event_column);
    void ExcludeColumns(const std::vector<std::string>& names);
    void AssignRowGroups();
    void ChooseRows(const RowOrderSettings& settings);
    void SumWeights();
    void WeighGroupRows(ResidentGroup& group);  // repeats the group's rows by the draw
    void StartRound();
    bool RoundComplete() const;
    size_t RoundBatches() const;
    // PartRowsOfGroup, those not used (Rows to use) left out.
    std::vector<size_t> UsedRowsOfGroup(int group, int64_t rows_in_group, const arrow::ChunkedArray* partition,
                                        std::string& problem) const;
    ResidentGroup ReadKeptGroup(int group);
    void ShuffleEpochGroupOrder();
    bool LoadNextRowGroup();  // adds the next group with rows to the window; false if none is left
    void FillWindow();
    void WarnSingleClassGroups() const;
    size_t CountPartitionRowsInGroup(int row_group_idx) const;
    // This part's rows of row group `group` (rows within it, in order): those
    // whose `partition` value (the group's partition column, when the batcher
    // has one) is this batcher's, else its row split's bucket, else every row.
    // Empty with `problem` when the partition column is missing or not int8.
    // What LoadNextRowGroup serves, TrainSourceItems lists and
    // VisitPartColumns visits.
    std::vector<size_t> PartRowsOfGroup(int group, int64_t rows_in_group, const arrow::ChunkedArray* partition,
                                        std::string& problem) const;
    // The run's label policy (TOFIX242 2.4b): every label cell becomes its
    // class through it (a text label too, which needs one). Null: a number
    // label read as a whole class number.
    std::shared_ptr<const LabelPolicy> label_policy_;
    std::optional<RoleTransform> role_transform_;  // SetRoleTransform's
};

} // namespace cyxwiz
