#include "sparse_feature_dataset_batcher.h"
#include "sample_transform_history.h"
#include "batch_uploads.h"
#include "split_partitioning.h"
#include "split_row_order.h"
#include "class_label_range.h"
#include "file_order_split.h"
#include "label_policy.h"
#include "normalize_divisor.h"
#include "table_row_facts.h"

#include "materialization_memory_guard.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cyxwiz {
namespace {

// The copy budget's name for this batcher's uploads (batch_uploads.h).
constexpr const char* kUploader = "SparseFeatureDatasetBatcher";

constexpr size_t kInspectionPreviewLimit = 32;

const char* PhaseName(BatcherPhase phase) {
    switch (phase) {
    case BatcherPhase::Train:
        return "train";
    case BatcherPhase::Val:
        return "val";
    case BatcherPhase::Test:
        return "test";
    }
    return "unknown";
}

} // namespace

MaterializationMemoryEstimate EstimateSparseBatchDensificationMemory(
    uint64_t rows,
    uint64_t features) {
    MaterializationMemoryEstimate estimate;
    estimate.rows = rows;
    estimate.output_features = features;
    estimate.bytes_per_value = sizeof(float);
    uint64_t cells = 0;
    estimate.overflow = !CheckedMulU64(rows, features, cells) ||
        !CheckedMulU64(cells, sizeof(float), estimate.raw_output_bytes);
    estimate.temporary_bytes = estimate.raw_output_bytes;
    uint64_t peak = 0;
    if (!CheckedAddU64(estimate.raw_output_bytes,
                       estimate.temporary_bytes, peak)) {
        estimate.overflow = true;
    }
    estimate.estimated_peak_bytes = estimate.overflow
        ? (std::numeric_limits<uint64_t>::max)()
        : peak;
    estimate.confidence = "high";
    return estimate;
}

SparseFeatureDatasetBatcher::SparseFeatureDatasetBatcher(
    std::shared_ptr<const SparseFeatureDataset> dataset,
    size_t batch_size,
    bool shuffle,
    float train_split,
    bool is_training,
    BatcherPhase split_phase,
    float val_split,
    uint32_t seed,
    bool balance_classes,
    const std::string& balance_mode,
    const std::string& balance_target,
    uint32_t balance_seed,
    MaterializationMemoryContext memory_context,
    bool stratified,
    bool full_dataset,
    bool sparse_feature_output,
    SparseSplitRule split_rule)
    : dataset_(std::move(dataset))
    , split_phase_(split_phase)
    , sparse_feature_output_(sparse_feature_output)
    , memory_context_(std::move(memory_context)) {
    if (!dataset_) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher requires a dataset");
    }
    if (batch_size == 0) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher batch_size must be at least 1");
    }

    const int64_t num_rows = dataset_->GetNumRows();
    const float safe_train_split = std::clamp(train_split, 0.0f, 1.0f);
    const float safe_val_split = std::clamp(val_split, 0.0f, 1.0f);
    if (val_split <= 0.0f && split_phase_ == BatcherPhase::Train &&
        !is_training) {
        split_phase_ = BatcherPhase::Val;
    }

    if (full_dataset) {
        part_rows_.resize(static_cast<size_t>(num_rows));
        std::iota(part_rows_.begin(), part_rows_.end(), size_t{0});
    } else if (!dataset_->GetPartition().empty()) {
        // Marked by the pipeline run: the rows the vectorizer learned from
        // are the Train rows (TOFIX178 S0-g2).
        const auto& partitions = dataset_->GetPartition();
        const int8_t want = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
        for (int64_t row = 0; row < num_rows; ++row)
            if (partitions[static_cast<size_t>(row)] == want) part_rows_.push_back(static_cast<size_t>(row));
    } else if (stratified || split_rule.shared) {
        // The shared split rule: every phase's batcher marks the same rows.
        std::vector<uint32_t> class_of_row;
        if (stratified) {
            if (!dataset_->GetLabels()) {
                throw std::invalid_argument(
                    "SparseFeatureDatasetBatcher stratified split requires labels");
            }
            class_of_row.reserve(static_cast<size_t>(num_rows));
            if (split_rule.quantile_bins) {
                // A continuous target: by its quantile bins (owner Q19).
                std::vector<double> sample;
                const size_t stride = QuantileBins::SampleStride(static_cast<size_t>(num_rows));
                for (int64_t row = 0; row < num_rows; row += static_cast<int64_t>(stride))
                    sample.push_back(ReadLabel(row, false).scalar);
                const auto bins = QuantileBins::FromSample(std::move(sample), static_cast<size_t>(num_rows));
                for (int64_t row = 0; row < num_rows; ++row)
                    class_of_row.push_back(bins.BinOf(ReadLabel(row, false).scalar));
            } else {
                std::map<int64_t, uint32_t> ids;
                for (int64_t row = 0; row < num_rows; ++row) {
                    const auto [it, added] =
                        ids.emplace(ReadLabel(row, true).class_index, static_cast<uint32_t>(ids.size()));
                    (void)added;
                    class_of_row.push_back(it->second);
                }
            }
        }
        const float test_split = split_rule.test_split > 0.0f
            ? split_rule.test_split
            : std::max(0.0f, 1.0f - safe_train_split - safe_val_split);
        const auto partitions = AssignSplitPartitions(
            static_cast<size_t>(num_rows), class_of_row, safe_train_split, safe_val_split, test_split,
            split_rule.shuffle, split_rule.seed);
        const int8_t want = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
        for (int64_t row = 0; row < num_rows; ++row)
            if (partitions[static_cast<size_t>(row)] == want) part_rows_.push_back(static_cast<size_t>(row));
    } else {
        const auto [train_count, val_end] = FileOrderSplitEnds(num_rows, train_split, val_split);
        int64_t begin = 0;
        int64_t end = train_count;
        if (split_phase_ == BatcherPhase::Val) {
            begin = train_count;
            end = val_end;
        } else if (split_phase_ == BatcherPhase::Test) {
            begin = val_end;
            end = num_rows;
        }
        part_rows_.resize(static_cast<size_t>(std::max<int64_t>(0, end - begin)));
        std::iota(part_rows_.begin(), part_rows_.end(), static_cast<size_t>(begin));
    }
    RowOrderSettings order;
    order.batch_size = OrderBatchSize(batch_size);
    order.shuffle = shuffle;
    order.seed = seed;
    if (balance_classes && is_training && split_phase_ == BatcherPhase::Train && dataset_->GetLabels()) {
        order.balance_mode = balance_mode;
        order.balance_target = balance_target;
        order.balance_seed = balance_seed;
    }
    SetRows(order);

    const size_t planned_rows = LargestBatch();
    dense_batch_memory_estimate_ = EstimateSparseBatchDensificationMemory(
        static_cast<uint64_t>(planned_rows),
        static_cast<uint64_t>(dataset_->GetNumFeatures()));
    dense_batch_memory_decision_ = EvaluateMaterializationMemory(
        dense_batch_memory_estimate_, memory_context_);
    if (!sparse_feature_output_ && planned_rows > 0 &&
        dense_batch_memory_decision_.blocked) {
        throw std::length_error(BuildMaterializationMemoryPreflightMessage(
            "SparseFeatureDatasetBatcher",
            "features",
            dense_batch_memory_estimate_,
            dense_batch_memory_decision_,
            "Reduce batch_size or feature width before training."));
    }

    spdlog::info(
        "SparseFeatureDatasetBatcher: {} split{}, {} samples, {} features, "
        "batch_size={}, shuffle={}, output={}, batch_dense_peak={}",
        PhaseName(split_phase_),
        !full_dataset && !dataset_->GetPartition().empty() ? " (rows marked by the pipeline run)" : "",
        GetNumSamples(), dataset_->GetNumFeatures(),
        batch_size, shuffle,
        sparse_feature_output_ ? "sparse CSR" : "dense Tensor",
        FormatMaterializationBytes(
            dense_batch_memory_estimate_.estimated_peak_bytes));
}

void SparseFeatureDatasetBatcher::SetRows(const RowOrderSettings& settings) {
    order_ = RowOrder(settings);
    next_batch_ = 0;
    std::vector<int> classes;
    if (settings.ReadsClasses() && dataset_->GetLabels() && !continuous_target_ && !part_rows_.empty()) {
        classes.assign(static_cast<size_t>(dataset_->GetNumRows()), -1);
        NumberedClasses numbered(dataset_->GetLabelName());
        const auto read = numbered.Read(*dataset_->GetLabels(), part_rows_, classes);
        if (read.ok()) {
            numbered.Finish(classes);
        } else {
            classes.clear();
            spdlog::warn("SparseFeatureDatasetBatcher: the classes of the rows could not be read ({})", read.ToString());
        }
    }
    order_.SetRows(part_rows_, {classes, {}, {}});
    if (!order_.Note().empty()) spdlog::warn("SparseFeatureDatasetBatcher: {}", order_.Note());
    order_.BeginEpoch();
}

void SparseFeatureDatasetBatcher::SetLoader(const RowOrderSettings& settings) {
    SetRows(settings);
    if (!sparse_feature_output_) ValidateDenseBatchMemory(LargestBatch());
}

size_t SparseFeatureDatasetBatcher::LargestBatch() const {
    const RowOrderSettings& settings = order_.Settings();
    return std::min(static_cast<size_t>(settings.batch_size), order_.Rows()) *
           static_cast<size_t>(std::max(1, settings.loader.views_per_row));
}

SparseFeatureDatasetBatcher::LabelValue
SparseFeatureDatasetBatcher::ReadLabel(
    int64_t row,
    bool require_class_index) const {
    const auto& labels = dataset_->GetLabels();
    if (!labels) {
        throw std::runtime_error(
            "SparseFeatureDatasetBatcher has no label column");
    }
    if (row < 0 || row >= labels->length()) {
        throw std::out_of_range(
            "SparseFeatureDatasetBatcher label row is out of range");
    }

    int64_t local = row;
    std::shared_ptr<arrow::Array> chunk;
    for (int index = 0; index < labels->num_chunks(); ++index) {
        const auto& candidate = labels->chunk(index);
        if (local < candidate->length()) {
            chunk = candidate;
            break;
        }
        local -= candidate->length();
    }
    if (!chunk || chunk->IsNull(local)) {
        throw std::runtime_error(
            "SparseFeatureDatasetBatcher encountered a null label");
    }

    LabelValue value;
    bool exact_integer = false;
    const auto set_signed = [&](int64_t label) {
        value.scalar = static_cast<double>(label);
        value.class_index = label;
        exact_integer = true;
    };
    const auto set_unsigned = [&](uint64_t label) {
        value.scalar = static_cast<double>(label);
        if (label <= static_cast<uint64_t>(
                (std::numeric_limits<int64_t>::max)())) {
            value.class_index = static_cast<int64_t>(label);
            exact_integer = true;
        } else if (require_class_index) {
            throw std::runtime_error(
                "SparseFeatureDatasetBatcher classification label exceeds "
                "int64");
        }
    };
    switch (chunk->type_id()) {
    case arrow::Type::DOUBLE:
        value.scalar =
            std::static_pointer_cast<arrow::DoubleArray>(chunk)->Value(local);
        break;
    case arrow::Type::FLOAT:
        value.scalar =
            std::static_pointer_cast<arrow::FloatArray>(chunk)->Value(local);
        break;
    case arrow::Type::INT64:
        set_signed(
            std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(local));
        break;
    case arrow::Type::INT32:
        set_signed(
            std::static_pointer_cast<arrow::Int32Array>(chunk)->Value(local));
        break;
    case arrow::Type::INT16:
        set_signed(
            std::static_pointer_cast<arrow::Int16Array>(chunk)->Value(local));
        break;
    case arrow::Type::INT8:
        set_signed(
            std::static_pointer_cast<arrow::Int8Array>(chunk)->Value(local));
        break;
    case arrow::Type::UINT64:
        set_unsigned(
            std::static_pointer_cast<arrow::UInt64Array>(chunk)->Value(local));
        break;
    case arrow::Type::UINT32:
        set_unsigned(
            std::static_pointer_cast<arrow::UInt32Array>(chunk)->Value(local));
        break;
    case arrow::Type::UINT16:
        set_unsigned(
            std::static_pointer_cast<arrow::UInt16Array>(chunk)->Value(local));
        break;
    case arrow::Type::UINT8:
        set_unsigned(
            std::static_pointer_cast<arrow::UInt8Array>(chunk)->Value(local));
        break;
    default:
        throw std::runtime_error(
            "SparseFeatureDatasetBatcher requires numeric labels, got " +
            chunk->type()->ToString());
    }

    if (!std::isfinite(value.scalar)) {
        throw std::runtime_error(
            "SparseFeatureDatasetBatcher encountered a non-finite label");
    }
    if (require_class_index && !exact_integer) {
        constexpr double kInt64Minimum = -9223372036854775808.0;
        constexpr double kInt64MaximumExclusive = 9223372036854775808.0;
        if (value.scalar < kInt64Minimum ||
            value.scalar >= kInt64MaximumExclusive ||
            std::trunc(value.scalar) != value.scalar) {
            throw std::runtime_error(
                "SparseFeatureDatasetBatcher classification labels must be "
                "integral int64 values");
        }
        value.class_index = static_cast<int64_t>(value.scalar);
    }
    return value;
}

void SparseFeatureDatasetBatcher::ValidateDenseBatchMemory(size_t rows) const {
    const auto estimate = EstimateSparseBatchDensificationMemory(
        static_cast<uint64_t>(rows),
        static_cast<uint64_t>(dataset_->GetNumFeatures()));
    const auto decision = EvaluateMaterializationMemory(
        estimate, memory_context_);
    if (decision.blocked) {
        throw std::length_error(BuildMaterializationMemoryPreflightMessage(
            "SparseFeatureDatasetBatcher",
            "features",
            estimate,
            decision,
            "Reduce batch_size or feature width before training."));
    }
    if (estimate.raw_output_bytes >
        static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        throw std::length_error(
            "SparseFeatureDatasetBatcher dense batch exceeds size_t");
    }
}

Batch SparseFeatureDatasetBatcher::GetNextBatch() {
    if (IsEpochComplete()) {
        return {};
    }
    const auto rows = order_.Batch(next_batch_);
    Batch batch = AssembleBatch({rows.begin(), rows.end()});
    ++next_batch_;
    batch.last = IsEpochComplete();
    return batch;
}

void SparseFeatureDatasetBatcher::SkipBatches(size_t batches) {
    next_batch_ += std::min(batches, order_.Batches() - std::min(next_batch_, order_.Batches()));
}

size_t SparseFeatureDatasetBatcher::SourceSampleCount() const {
    return dataset_ ? static_cast<size_t>(dataset_->GetNumRows()) : 0;
}

std::optional<Batch> SparseFeatureDatasetBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (!dataset_ || indices.empty()) return std::nullopt;
    std::vector<int64_t> rows;
    rows.reserve(indices.size());
    for (size_t index : indices) {
        if (index >= static_cast<size_t>(dataset_->GetNumRows()))
            throw std::out_of_range("row " + std::to_string(index) + " is outside the " +
                                    std::to_string(dataset_->GetNumRows()) + " rows");
        rows.push_back(static_cast<int64_t>(index));
    }
    return AssembleBatch(std::move(rows));
}

int64_t SparseFeatureDatasetBatcher::ClassOfRow(int64_t row) const {
    if (label_policy_) return label_policy_->ClassOf(ReadLabel(row, false).scalar, BatcherPhaseName(split_phase_), row);
    return ReadLabel(row, true).class_index;
}

std::optional<BatcherPhase> SparseFeatureDatasetBatcher::SourceSamplePart(size_t index) const {
    // This batcher holds one part of the split.
    return std::binary_search(part_rows_.begin(), part_rows_.end(), index) ? std::optional<BatcherPhase>(split_phase_)
                                                                           : std::nullopt;
}

// These rows as one batch: CSR or dense features, Normalize, the label form
// and the inspection.
Batch SparseFeatureDatasetBatcher::AssembleBatch(std::vector<int64_t> batch_rows) {
    const int64_t* const rows = batch_rows.data();
    const size_t actual_batch_size = batch_rows.size();
    const size_t num_features =
        static_cast<size_t>(dataset_->GetNumFeatures());
    const auto& offsets = dataset_->GetRowOffsets();
    const auto& columns = dataset_->GetColumnIndices();
    const auto& values = dataset_->GetValues();

    Batch batch;
    // Centering changes implicit zeros. Keep the requested output mode so
    // replacing the transform can return to CSR without reconfiguring it.
    if (sparse_feature_output_ && norm_mean_ == 0.0f) {
        SparseFeatureBatch sparse;
        sparse.rows = actual_batch_size;
        sparse.columns = num_features;
        sparse.row_offsets.reserve(actual_batch_size + 1);
        sparse.row_offsets.push_back(0);

        size_t selected_nnz = 0;
        for (size_t batch_row = 0;
             batch_row < actual_batch_size;
             ++batch_row) {
            const int64_t source_row = rows[batch_row];
            const size_t begin = static_cast<size_t>(
                offsets[static_cast<size_t>(source_row)]);
            const size_t end = static_cast<size_t>(
                offsets[static_cast<size_t>(source_row + 1)]);
            const size_t row_nnz = end - begin;
            if (row_nnz > static_cast<size_t>(
                    (std::numeric_limits<int32_t>::max)()) - selected_nnz) {
                throw std::length_error(
                    "SparseFeatureDatasetBatcher batch nnz exceeds int32");
            }
            selected_nnz += row_nnz;
            sparse.row_offsets.push_back(
                static_cast<int32_t>(selected_nnz));
        }
        sparse.column_indices.reserve(selected_nnz);
        sparse.values.reserve(selected_nnz);
        for (size_t batch_row = 0;
             batch_row < actual_batch_size;
             ++batch_row) {
            const int64_t source_row = rows[batch_row];
            const size_t begin = static_cast<size_t>(
                offsets[static_cast<size_t>(source_row)]);
            const size_t end = static_cast<size_t>(
                offsets[static_cast<size_t>(source_row + 1)]);
            sparse.column_indices.insert(
                sparse.column_indices.end(),
                columns.begin() + static_cast<std::ptrdiff_t>(begin),
                columns.begin() + static_cast<std::ptrdiff_t>(end));
            for (size_t index = begin; index < end; ++index) {
                sparse.values.push_back(
                    normalize_ ? values[index] / norm_std_ : values[index]);
            }
        }
        // The first Linear uploads the three CSR arrays for its product.
        RecordVariableBatchUpload(kUploader, "csr row offsets", BatchUploadReason::Batch, sparse.row_offsets.size(),
                                  DataType::Int32);
        RecordVariableBatchUpload(kUploader, "csr column indices", BatchUploadReason::Batch,
                                  sparse.column_indices.size(), DataType::Int32);
        RecordVariableBatchUpload(kUploader, "csr values", BatchUploadReason::Batch, sparse.values.size(),
                                  DataType::Float32);
        batch.sparse_features = std::move(sparse);
    } else {
        ValidateDenseBatchMemory(actual_batch_size);
        uint64_t dense_cells = 0;
        if (!CheckedMulU64(actual_batch_size, num_features, dense_cells) ||
            dense_cells > static_cast<uint64_t>(
                (std::numeric_limits<size_t>::max)())) {
            throw std::length_error(
                "SparseFeatureDatasetBatcher dense cell count overflow");
        }
        std::vector<float> dense(static_cast<size_t>(dense_cells), 0.0f);
        for (size_t batch_row = 0;
             batch_row < actual_batch_size;
             ++batch_row) {
            const int64_t source_row = rows[batch_row];
            const size_t begin = static_cast<size_t>(
                offsets[static_cast<size_t>(source_row)]);
            const size_t end = static_cast<size_t>(
                offsets[static_cast<size_t>(source_row + 1)]);
            for (size_t index = begin; index < end; ++index) {
                dense[batch_row * num_features +
                      static_cast<size_t>(columns[index])] = values[index];
            }
        }
        if (normalize_) {
            for (float& value : dense) {
                value = (value - norm_mean_) / norm_std_;
            }
        }
        batch.data = HostBatchTensor(kUploader, "features", {actual_batch_size, num_features}, dense.data());
    }
    const auto& labels = dataset_->GetLabels();
    if (labels) {
        // A label is read in the run's target form; without one it is not
        // read (no form is guessed).
        if (!target_form_)
            throw std::runtime_error("SparseFeatureDatasetBatcher: the label has no target form: the run's role "
                                     "transform was not set before the first batch");
        // Fill the final host buffer once. Tensor validates shape and byte
        // products before allocation and zeroes the inactive one-hot cells.
        if (target_form_ == TargetForm::Float) {
            batch.labels = Tensor({actual_batch_size, 1}, DataType::Float32);
            auto* output = batch.labels.MutableData<float>();
            for (size_t row = 0; row < actual_batch_size; ++row) {
                double value = ReadLabel(rows[row], false).scalar;
                if (!target_scales_.empty()) value = (value - target_offsets_[0]) / target_scales_[0];
                if (!std::isfinite(value) || std::abs(value) > (std::numeric_limits<float>::max)()) {
                    throw std::runtime_error("SparseFeatureDatasetBatcher target exceeds Float32 at row " +
                                             std::to_string(rows[row]));
                }
                output[row] = static_cast<float>(value);
                if (value != 0.0 && output[row] == 0.0f) {
                    throw std::runtime_error("SparseFeatureDatasetBatcher target underflows Float32 at row " +
                                             std::to_string(rows[row]));
                }
            }
        } else if (target_form_ == TargetForm::ClassIndex) {
            batch.labels = Tensor({actual_batch_size}, DataType::Int32);
            auto* output = batch.labels.MutableData<int32_t>();
            for (size_t row = 0; row < actual_batch_size; ++row) {
                const int64_t label = ClassOfRow(rows[row]);
                if (label < (std::numeric_limits<int32_t>::min)() ||
                    label > (std::numeric_limits<int32_t>::max)()) {
                    throw std::runtime_error(
                        "SparseFeatureDatasetBatcher class index exceeds int32");
                }
                output[row] = static_cast<int32_t>(label);
            }
        } else {
            batch.labels = Tensor({actual_batch_size, num_classes_}, DataType::Float32);
            auto* output = batch.labels.MutableData<float>();
            for (size_t row = 0; row < actual_batch_size; ++row) {
                const int64_t label = ClassOfRow(rows[row]);
                CheckClassLabelInWidth("SparseFeatureDatasetBatcher", label, num_classes_);
                output[row * num_classes_ + static_cast<size_t>(label)] = 1.0f;
            }
        }
        RecordBatchUpload(kUploader, "labels", BatchUploadReason::Batch, batch.labels.Shape(),
                          batch.labels.GetDataType());
    }

    if (batch_inspection_enabled_) {
        PopulateInspection(batch, rows, actual_batch_size);
    }
    batch.size = actual_batch_size;
    // Each sample's dataset row, as the Arrow batcher gives it: a test run
    // keeps them, and the level 3 oracle reads the epoch order from them.
    batch.row_ids = std::move(batch_rows);  // `rows` goes on reading them
    if (TakeTrace(actual_batch_size)) try {
        auto trace=std::make_shared<backward_history::BatchReceipt>();
        trace->rows=batch.row_ids;
        trace->origin={backward_history::ReaderKind::Sparse,order_.Place()};
        trace->Add("Read sparse row","Sparse features",batch.HasSparseFeatures()?"CSR":"Dense batch",[&](size_t i) {
            const auto row=static_cast<size_t>(rows[i]);
            return std::to_string(offsets[row+1]-offsets[row])+" stored entries   "+
                   std::to_string(num_features)+" features";
        });
        batch.trace=std::move(trace);
    } catch (...) { /* Recording must not change the feature path. */ }
    return batch;
}

std::vector<std::string> SparseFeatureDatasetBatcher::ClassNames() const {
    if (!target_form_ || continuous_target_ || !dataset_) return {};
    const auto& names = dataset_->GetClassNames();
    if (!label_policy_ || label_policy_->classes.empty()) return names;
    // The policy numbered the label codes (a set that is not 0..K-1): each
    // class is named by the set's name of its code, when the set has one.
    std::vector<std::string> named = label_policy_->classes;
    for (const auto& [code, c] : label_policy_->number_classes) {
        const auto index = static_cast<size_t>(c);
        if (code >= 0.0 && code < static_cast<double>(names.size()) && index < named.size())
            named[index] = names[static_cast<size_t>(code)];
    }
    return named;
}

void SparseFeatureDatasetBatcher::SetRoleTransform(const RoleTransform& transform) {
    if (transform.form == TargetForm::OneHot && transform.classes == 0) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher one-hot width must be positive");
    }
    if (transform.form == TargetForm::Float && transform.target_width > 1) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher reads one target column");
    }
    if (transform.target_scales.size() != transform.target_offsets.size() || transform.target_scales.size() > 1) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher target transform must have one column");
    }
    if (!transform.target_scales.empty() &&
        (!std::isfinite(transform.target_offsets[0]) || !std::isfinite(transform.target_scales[0]) ||
         transform.target_scales[0] <= 0.0)) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher target transform requires a finite offset and positive finite scale");
    }
    const float mean = transform.normalize ? transform.norm_mean : 0.0f;
    if (!std::isfinite(mean)) {
        throw std::invalid_argument(
            "SparseFeatureDatasetBatcher normalization requires a finite mean");
    }
    if (sparse_feature_output_ && mean != 0.0f) {
        ValidateDenseBatchMemory(LargestBatch());
        spdlog::info(
            "SparseFeatureDatasetBatcher: non-zero mean normalization "
            "requires the guarded dense batch path");
    }
    // Complete validation and all allocating copies before replacing a live
    // role. An unsuccessful update leaves both the metadata and batch intact.
    RoleTransform next = transform;
    auto offsets = next.target_offsets;
    auto scales = next.target_scales;
    role_transform_ = std::move(next);
    target_form_ = role_transform_->form;
    continuous_target_ = target_form_ == TargetForm::Float && role_transform_->target_width > 0;
    num_classes_ = role_transform_->classes;
    target_offsets_ = std::move(offsets);
    target_scales_ = std::move(scales);
    label_policy_ = role_transform_->labels;
    normalize_ = role_transform_->normalize;
    norm_mean_ = mean;
    norm_std_ = normalize_ ? NormalizeDivisor(role_transform_->norm_std) : 1.0f;
}

void SparseFeatureDatasetBatcher::SetSparseFeatureOutput(bool enable) {
    if (!enable || norm_mean_ != 0.0f) {
        ValidateDenseBatchMemory(LargestBatch());
    }
    sparse_feature_output_ = enable;
}

void SparseFeatureDatasetBatcher::PopulateInspection(
    Batch& batch,
    const int64_t* rows,
    size_t actual_batch_size) const {
    auto& inspection = batch.inspection;
    inspection.available = true;
    inspection.row_count = actual_batch_size;
    inspection.feature_column_count =
        static_cast<size_t>(dataset_->GetNumFeatures());
    inspection.label_column_count = dataset_->GetLabels() ? 1 : 0;
    inspection.feature_columns_truncated =
        inspection.feature_column_count > kInspectionPreviewLimit;
    const size_t preview_count = std::min(
        inspection.feature_column_count, kInspectionPreviewLimit);
    inspection.feature_columns_preview.reserve(preview_count);
    const auto& names = dataset_->GetFeatureNames();
    for (size_t feature = 0; feature < preview_count; ++feature) {
        inspection.feature_columns_preview.push_back({
            names.empty() ? "feature_" + std::to_string(feature)
                          : names[feature],
            "float32 (CSR)"});
    }
    if (const auto& labels = dataset_->GetLabels()) {
        inspection.label_columns_preview.push_back({
            dataset_->GetLabelName(), labels->type()->ToString()});
    }
    for (size_t row = 0; row < actual_batch_size; ++row) {
        const int64_t source_row = rows[row];
        inspection.inspected_value_count += static_cast<uint64_t>(
            dataset_->GetRowOffsets()[static_cast<size_t>(source_row + 1)] -
            dataset_->GetRowOffsets()[static_cast<size_t>(source_row)]);
    }
    inspection.null_summary_available = false;
}

} // namespace cyxwiz
