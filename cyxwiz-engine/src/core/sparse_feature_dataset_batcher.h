#pragma once

#include "dataset_batcher.h"
#include "materialization_memory_types.h"
#include "sparse_feature_dataset.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

/**
 * Estimate peak memory for controlled batch-local CSR densification.
 * raw_output_bytes is the row-major host buffer; temporary_bytes accounts for
 * the ArrayFire-backed Tensor receiving the same values.
 */
MaterializationMemoryEstimate EstimateSparseBatchDensificationMemory(
    uint64_t rows,
    uint64_t features);

/**
 * Batches an immutable SparseFeatureDataset into the existing dense Batch
 * contract without ever allocating a full rows-by-features dataset matrix.
 */
// The split (TOFIX178 S0-g1): the shared rule (split_partitioning.h) with
// the Data Split's shuffle and seed, the same for every phase's batcher. A
// stratified split always uses it; `shared` uses it unstratified too.
struct SparseSplitRule {
    bool shared = false;
    bool shuffle = true;
    uint32_t seed = 42;
    float test_split = 0.0f;  // 0: the rest after train and validation
    // Stratified with a continuous target: by quantile bins of the label
    // (split_partitioning.h QuantileBins, owner Q19), not by its values.
    bool quantile_bins = false;
};

class SparseFeatureDatasetBatcher final : public IBatcher {
public:
    SparseFeatureDatasetBatcher(
        std::shared_ptr<const SparseFeatureDataset> dataset,
        size_t batch_size,
        bool shuffle = true,
        float train_split = 0.8f,
        bool is_training = true,
        BatcherPhase split_phase = BatcherPhase::Train,
        float val_split = 0.0f,
        uint32_t seed = 42,
        bool balance_classes = false,
        const std::string& balance_mode = "none",
        const std::string& balance_target = "max",
        uint32_t balance_seed = 42,
        MaterializationMemoryContext memory_context = {},
        bool stratified = false,
        bool full_dataset = false,
        bool sparse_feature_output = false,
        SparseSplitRule split_rule = {});
    // The order reads the part's rows in place.
    SparseFeatureDatasetBatcher(const SparseFeatureDatasetBatcher&) = delete;
    SparseFeatureDatasetBatcher& operator=(const SparseFeatureDatasetBatcher&) = delete;

    // Everything the Data Loader says of this part, as
    // ArrowDatasetBatcher::SetLoader takes it. These rows have no column to
    // weigh them by, and no length.
    void SetLoader(const RowOrderSettings& settings);

    Batch GetNextBatch() override;
    void Reset() override {
        order_.BeginEpoch();
        next_batch_ = 0;
    }
    // The epoch is ordered from `seed` alone, so a resumed run replays its
    // order, as the Arrow batcher does (TOFIX228 1.6, ORA-28).
    bool BeginEpoch(uint64_t seed) override {
        order_.BeginEpoch(seed);
        next_batch_ = 0;
        return true;
    }
    bool IsEpochComplete() const override { return next_batch_ >= order_.Batches(); }
    size_t GetNumBatches() const override { return order_.Batches(); }
    size_t GetNumSamples() const override { return order_.Rows(); }
    // The cursor moves: the order knows any batch by its number, and a batch
    // draws nothing.
    void SkipBatches(size_t batches) override;
    // Rows of the dataset by number, as validation sees them (TOFIX178 6.0b).
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    size_t SourceSampleCount() const override;
    // This batcher's part when the row is in it (it holds one part).
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override;

    // The role transform: the target form, Normalize (a non-zero mean needs
    // dense batches) and the label policy (each class label goes through it:
    // a label set 1..K is numbered from 0; none: the label is read as a
    // whole class number). Throws for a Normalize std of 0.
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return role_transform_ ? &*role_transform_ : nullptr; }
    // The classes in label order (TOFIX242 2.4e, L5): the set's names of its
    // label codes, in the label policy's order when it numbered them; none
    // for a continuous target.
    std::vector<std::string> ClassNames() const override;
    void SetFlatten(bool /*flatten*/) override {}
    void SetBatchInspectionEnabled(bool enable) override {
        batch_inspection_enabled_ = enable;
    }
    void SetDropLast(bool drop_last) override { order_.SetDropLast(drop_last); }
    void SetSparseFeatureOutput(bool enable) override;
    // This part's rows (before balancing), as the split gave them.
    const std::vector<size_t>& PartRows() const { return part_rows_; }

    const MaterializationMemoryEstimate& GetDenseBatchMemoryEstimate() const {
        return dense_batch_memory_estimate_;
    }
    const MaterializationMemoryDecision& GetDenseBatchMemoryDecision() const {
        return dense_batch_memory_decision_;
    }

private:
    struct LabelValue {
        double scalar = 0.0;
        int64_t class_index = 0;
    };

    LabelValue ReadLabel(int64_t row, bool require_class_index) const;
    int64_t ClassOfRow(int64_t row) const;  // through the label policy when there is one
    void SetRows(const RowOrderSettings& settings);
    // The rows of the largest batch of an epoch, each view counted.
    size_t LargestBatch() const;
    void ValidateDenseBatchMemory(size_t rows) const;
    Batch AssembleBatch(std::vector<int64_t> rows);
    void PopulateInspection(Batch& batch,
                            const int64_t* rows,
                            size_t actual_batch_size) const;

    std::shared_ptr<const SparseFeatureDataset> dataset_;
    BatcherPhase split_phase_ = BatcherPhase::Train;

    std::vector<size_t> part_rows_;  // this part's rows, in file order
    std::vector<int> row_classes_;   // by the row's number, when the order reads them
    RowOrder order_;
    size_t next_batch_ = 0;

    bool normalize_ = false;
    float norm_mean_ = 0.0f;
    float norm_std_ = 1.0f;
    std::optional<TargetForm> target_form_;  // unset: no role transform yet
    bool continuous_target_ = false;         // the target's value, not a class
    size_t num_classes_ = 0;
    std::vector<double> target_offsets_;
    std::vector<double> target_scales_;
    bool batch_inspection_enabled_ = false;
    bool sparse_feature_output_ = false;
    std::shared_ptr<const LabelPolicy> label_policy_;
    std::optional<RoleTransform> role_transform_;  // SetRoleTransform's

    MaterializationMemoryContext memory_context_;
    MaterializationMemoryEstimate dense_batch_memory_estimate_;
    MaterializationMemoryDecision dense_batch_memory_decision_;
};

} // namespace cyxwiz
