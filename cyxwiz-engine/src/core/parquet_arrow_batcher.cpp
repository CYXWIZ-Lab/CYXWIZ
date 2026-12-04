#include "parquet_arrow_batcher.h"
#include "batch_uploads.h"

#include "data_budget.h"
#include "label_column_resolver.h"
#include "class_label_range.h"
#include "missing_values.h"
#include "feature_column_gather.h"
#include "class_balance.h"
#include "split_partitioning.h"
#include "cyxwiz/portable_random.h"

#include <arrow/array.h>
#include <arrow/chunked_array.h>
#include <arrow/table.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace cyxwiz {

// -----------------------------------------------------------------------------
// Constructor
// -----------------------------------------------------------------------------

ParquetArrowBatcher::ParquetArrowBatcher(
    std::shared_ptr<ParquetBackedDataset> dataset,
    const std::string& label_column,
    size_t batch_size,
    bool shuffle,
    float train_split,
    bool is_training,
    const std::string& partition_column,
    int partition_value,
    int num_workers,
    BatcherPhase split_phase,
    float val_split,
    uint32_t seed,
    std::shared_ptr<const LabelVocabulary> label_vocabulary)
    : dataset_(std::move(dataset)),
      label_column_(label_column),
      batch_size_(batch_size),
      shuffle_(shuffle),
      is_training_(is_training),
      num_workers_(std::max(0, num_workers)),
      train_split_(train_split),
      val_split_(val_split),
      split_phase_(split_phase),
      partition_column_(partition_column),
      partition_value_(partition_value),
      rng_(seed),
      label_vocabulary_(std::move(label_vocabulary)) {

    if (!dataset_) {
        spdlog::error("ParquetArrowBatcher: null dataset");
        return;
    }

    InitializeColumns();
    AssignRowGroups();

    // Count total samples in our assigned groups. Time-series materialized
    // tables use an internal partition column, so count only matching rows.
    num_samples_ = 0;
    for (int g : assigned_row_groups_) {
        num_samples_ += partition_column_.empty()
            ? static_cast<size_t>(dataset_->GetRowGroupSize(g))
            : CountPartitionRowsInGroup(g);
    }

    const char* phase_name = split_phase_ == BatcherPhase::Train ? "train" :
        (split_phase_ == BatcherPhase::Val ? "val" : "test");
    spdlog::info("ParquetArrowBatcher: {} ({} row groups assigned, {} samples, "
                 "{} features, batch_size={}, num_workers={}, label_col='{}', partition='{}')",
                 phase_name,
                 assigned_row_groups_.size(),
                 num_samples_,
                 num_features_,
                 batch_size_,
                 num_workers_,
                 label_column_,
                 partition_column_);

    Reset();
}

// -----------------------------------------------------------------------------
// InitializeColumns - find feature columns and label column in the schema
// -----------------------------------------------------------------------------

void ParquetArrowBatcher::InitializeColumns() {
    auto schema = dataset_->GetSchema();
    if (!schema) {
        spdlog::error("ParquetArrowBatcher::InitializeColumns: null schema");
        return;
    }

    const int num_cols = schema->num_fields();
    feature_cols_.clear();
    feature_cols_.reserve(num_cols);
    label_col_idx_ = -1;
    label_col_indices_.clear();

    // The label is the column the caller names; no name is no label. A named
    // column the file lacks is refused: this batcher once took a column with
    // a label-like name, then the last column, in its place.
    if (!label_column_.empty()) {
        label_col_idx_ = schema->GetFieldIndex(label_column_);
        if (label_col_idx_ < 0) {
            throw std::invalid_argument("ParquetArrowBatcher: label column '" + label_column_ +
                                        "' is not in the table (columns: " + ColumnNamesOf(*schema) + ")");
        }
    }
    if (label_col_idx_ >= 0) {
        label_col_indices_.push_back(label_col_idx_);
        // Text class labels need their vocabulary; reading them as numbers
        // trained every row as class 0 (TOFIX145).
        if (IsTextLabelType(*schema->field(label_col_idx_)->type()) && !label_vocabulary_) {
            throw std::invalid_argument("ParquetArrowBatcher: label column '" +
                                        schema->field(label_col_idx_)->name() +
                                        "' holds text; build its LabelVocabulary first");
        }
    }

    for (int i = 0; i < num_cols; ++i) {
        if (std::find(label_col_indices_.begin(), label_col_indices_.end(), i) !=
            label_col_indices_.end()) continue;
        const auto& field = schema->field(i);
        const auto& field_name = field->name();
        if (field_name.rfind("__", 0) == 0 ||
            (!partition_column_.empty() && field_name == partition_column_)) {
            continue;
        }
        if (IsNumericBatchFeatureType(field->type())) {
            feature_cols_.push_back(i);
        }
    }
    num_features_ = feature_cols_.size();
}

void ParquetArrowBatcher::ExcludeFeatureColumns(const std::vector<std::string>& names) {
    auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    if (names.empty() || !schema) return;
    std::vector<std::string> removed;
    for (const std::string& name : names) {
        const int index = schema->GetFieldIndex(name);
        if (index < 0) continue;
        const auto at = std::find(feature_cols_.begin(), feature_cols_.end(), index);
        if (at == feature_cols_.end()) continue;
        feature_cols_.erase(at);
        removed.push_back(name);
    }
    if (removed.empty()) return;
    num_features_ = feature_cols_.size();
    std::string list;
    for (const auto& name : removed) list += (list.empty() ? "" : ", ") + name;
    spdlog::info("ParquetArrowBatcher: {} column(s) kept out of the features by their roles ({}); {} feature columns",
                 removed.size(), list, num_features_);
}

void ParquetArrowBatcher::SetRegressionTargetWidth(
    size_t width, const std::string& target_base) {
    if (width < 1) {
        throw std::invalid_argument(
            "ParquetArrowBatcher regression target width must be at least 1");
    }
    auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    if (!schema || label_col_idx_ < 0) {
        throw std::invalid_argument(
            "ParquetArrowBatcher cannot configure regression targets without a primary target");
    }

    const std::string base =
        target_base.empty() ? label_column_ : target_base;
    label_col_indices_.clear();
    label_col_indices_.push_back(label_col_idx_);
    for (size_t target = 1; target < width; ++target) {
        const std::string name = base + "_" + std::to_string(target);
        const int index = schema->GetFieldIndex(name);
        if (index < 0) {
            throw std::invalid_argument(
                "ParquetArrowBatcher missing ordered regression target column '" +
                name + "'");
        }
        label_col_indices_.push_back(index);
    }

    feature_cols_.erase(
        std::remove_if(feature_cols_.begin(), feature_cols_.end(),
            [&](int index) {
                return std::find(label_col_indices_.begin(),
                                 label_col_indices_.end(), index) !=
                       label_col_indices_.end();
            }),
        feature_cols_.end());
    num_features_ = feature_cols_.size();
    spdlog::info(
        "ParquetArrowBatcher: configured {} ordered regression targets and {} features",
        label_col_indices_.size(), num_features_);
}

// -----------------------------------------------------------------------------
// Row-level splits for a table on disk (TOFIX154)
// -----------------------------------------------------------------------------

namespace {

// The copy budget's name for this batcher's uploads (batch_uploads.h).
constexpr const char* kUploader = "ParquetArrowBatcher";

// The class of each row of one chunk as a small id (ids assigned in order of
// first appearance); nulls are a class of their own.
void AppendClassIds(const arrow::Array& chunk, std::unordered_map<std::string, uint32_t>& ids,
                    std::vector<uint32_t>& out) {
    const auto id_of = [&ids](std::string key) {
        const auto it = ids.find(key);
        if (it != ids.end()) return it->second;
        const auto id = static_cast<uint32_t>(ids.size());
        ids.emplace(std::move(key), id);
        return id;
    };
    for (int64_t i = 0; i < chunk.length(); ++i) {
        if (chunk.IsNull(i)) {
            out.push_back(id_of(std::string("\0null", 5)));
            continue;
        }
        switch (chunk.type_id()) {
        case arrow::Type::STRING: {
            const auto view = static_cast<const arrow::StringArray&>(chunk).GetView(i);
            out.push_back(id_of(std::string(view)));
            break;
        }
        case arrow::Type::LARGE_STRING: {
            const auto view = static_cast<const arrow::LargeStringArray&>(chunk).GetView(i);
            out.push_back(id_of(std::string(view)));
            break;
        }
        case arrow::Type::INT64:
            out.push_back(id_of(std::to_string(static_cast<const arrow::Int64Array&>(chunk).Value(i))));
            break;
        case arrow::Type::INT32:
            out.push_back(id_of(std::to_string(static_cast<const arrow::Int32Array&>(chunk).Value(i))));
            break;
        default: {
            auto scalar = chunk.GetScalar(i);
            out.push_back(id_of(scalar.ok() ? (*scalar)->ToString() : std::string()));
            break;
        }
        }
    }
}

// A label cell with no value (empty, NaN, empty text): apart from a negative
// class, which is a value the class-range check refuses.
constexpr int64_t kMissingLabelClass = std::numeric_limits<int64_t>::min();

template <typename ArrayT>
void AppendIntegerClasses(const arrow::Array& chunk, std::vector<int64_t>& out) {
    const auto& values = static_cast<const ArrayT&>(chunk);
    for (int64_t i = 0; i < values.length(); ++i) {
        if (values.IsNull(i)) {
            out.push_back(kMissingLabelClass);
            continue;
        }
        // A float label as FillRows reads it (truncated, saturated); NaN is missing.
        if constexpr (std::is_floating_point_v<typename ArrayT::TypeClass::c_type>)
            out.push_back(std::isnan(values.Value(i)) ? kMissingLabelClass
                                                      : ClassLabelFromValue(static_cast<float>(values.Value(i))));
        else
            out.push_back(static_cast<int64_t>(values.Value(i)));
    }
}

// The class of each label cell as FillRows reads it: a number is its class
// (a float truncated, a negative number stays negative), a text its
// vocabulary index (-1 when unknown); kMissingLabelClass for a missing label
// (empty cell, NaN, empty text). False for a label type FillRows does not
// read, or a text label without its vocabulary.
bool AppendLabelClasses(const arrow::Array& chunk, const LabelVocabulary* vocabulary, std::vector<int64_t>& out) {
    switch (chunk.type_id()) {
    case arrow::Type::INT8: AppendIntegerClasses<arrow::Int8Array>(chunk, out); return true;
    case arrow::Type::INT16: AppendIntegerClasses<arrow::Int16Array>(chunk, out); return true;
    case arrow::Type::INT32: AppendIntegerClasses<arrow::Int32Array>(chunk, out); return true;
    case arrow::Type::INT64: AppendIntegerClasses<arrow::Int64Array>(chunk, out); return true;
    case arrow::Type::UINT8: AppendIntegerClasses<arrow::UInt8Array>(chunk, out); return true;
    case arrow::Type::UINT16: AppendIntegerClasses<arrow::UInt16Array>(chunk, out); return true;
    case arrow::Type::UINT32: AppendIntegerClasses<arrow::UInt32Array>(chunk, out); return true;
    case arrow::Type::UINT64: AppendIntegerClasses<arrow::UInt64Array>(chunk, out); return true;
    case arrow::Type::FLOAT: AppendIntegerClasses<arrow::FloatArray>(chunk, out); return true;
    case arrow::Type::DOUBLE: AppendIntegerClasses<arrow::DoubleArray>(chunk, out); return true;
    case arrow::Type::BOOL: {
        const auto& values = static_cast<const arrow::BooleanArray&>(chunk);
        for (int64_t i = 0; i < values.length(); ++i)
            out.push_back(values.IsNull(i) ? kMissingLabelClass : (values.Value(i) ? 1 : 0));
        return true;
    }
    case arrow::Type::STRING:
    case arrow::Type::LARGE_STRING:
        if (!vocabulary) return false;
        for (int64_t i = 0; i < chunk.length(); ++i) {
            if (chunk.IsNull(i)) {
                out.push_back(kMissingLabelClass);
                continue;
            }
            const std::string value =
                chunk.type_id() == arrow::Type::STRING
                    ? std::string(static_cast<const arrow::StringArray&>(chunk).GetView(i))
                    : std::string(static_cast<const arrow::LargeStringArray&>(chunk).GetView(i));
            out.push_back(value.empty() ? kMissingLabelClass : vocabulary->IndexOf(value));
        }
        return true;
    default:
        return false;
    }
}

// A split over the file's rows with nothing assigned yet: each row group's
// first row, and one bucket per row.
std::shared_ptr<ParquetRowSplit> UnassignedRowSplit(const ParquetBackedDataset& dataset) {
    auto split = std::make_shared<ParquetRowSplit>();
    int64_t rows = 0;
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g) {
        split->group_offset.push_back(rows);
        rows += dataset.GetRowGroupSize(g);
    }
    split->bucket.resize(static_cast<size_t>(rows));
    return split;
}

}  // namespace

std::shared_ptr<const ParquetRowSplit> BuildParquetRowSplit(const ParquetBackedDataset& dataset,
                                                            const std::string& stratify_column,
                                                            const std::array<double, 3>& ratios,
                                                            bool shuffle, uint32_t seed,
                                                            std::string& error) {
    auto split = UnassignedRowSplit(dataset);
    const int groups = dataset.GetNumRowGroups();
    const auto rows = static_cast<int64_t>(split->bucket.size());

    if (stratify_column.empty()) {
        // The shared split rule (split_partitioning.h), one class.
        SplitAssigner assigner({static_cast<uint64_t>(rows)}, static_cast<float>(ratios[0]),
                               static_cast<float>(ratios[1]), static_cast<float>(ratios[2]), shuffle, seed);
        for (int64_t row = 0; row < rows; ++row) {
            const auto bucket = static_cast<uint8_t>(assigner.Next(0));
            split->bucket[static_cast<size_t>(row)] = bucket;
            ++split->counts[bucket];
        }
        return split;
    }

    // Pass 1 counts each class's rows; pass 2 reads the column again rather
    // than keep a 4-byte class id per row.
    std::unordered_map<std::string, uint32_t> ids;
    std::vector<uint64_t> class_rows;
    std::vector<uint32_t> class_of;
    const auto classes_of_group = [&](int g) -> bool {
        class_of.clear();
        const auto column = dataset.ReadRowGroupColumn(g, stratify_column);
        if (!column) {
            error = "could not read the column '" + stratify_column + "' to split the rows";
            return false;
        }
        for (const auto& chunk : column->chunks()) AppendClassIds(*chunk, ids, class_of);
        return true;
    };
    for (int g = 0; g < groups; ++g) {
        if (!classes_of_group(g)) return nullptr;
        if (class_rows.size() < ids.size()) class_rows.resize(ids.size(), 0);
        for (const auto id : class_of) ++class_rows[id];
    }

    // Pass 2: the shared split rule (split_partitioning.h) row by row in file
    // order, so a table on disk splits exactly like the same rows in memory.
    SplitAssigner assigner(class_rows, static_cast<float>(ratios[0]), static_cast<float>(ratios[1]),
                           static_cast<float>(ratios[2]), shuffle, seed);
    for (int g = 0; g < groups; ++g) {
        if (!classes_of_group(g)) return nullptr;
        const int64_t offset = split->group_offset[static_cast<size_t>(g)];
        for (size_t i = 0; i < class_of.size(); ++i) {
            const auto bucket = static_cast<uint8_t>(assigner.Next(class_of[i]));
            split->bucket[static_cast<size_t>(offset) + i] = bucket;
            ++split->counts[bucket];
        }
    }
    return split;
}

std::shared_ptr<const ParquetRowSplit> ParquetRowSplitFromPartition(const ParquetBackedDataset& dataset,
                                                                    std::string& error) {
    auto split = UnassignedRowSplit(dataset);
    const std::string column_name = kSplitPartitionColumn;
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g) {
        const auto column = dataset.ReadRowGroupColumn(g, column_name);
        if (!column) {
            error = "could not read the rows' partition column '" + column_name + "'";
            return nullptr;
        }
        auto row = static_cast<size_t>(split->group_offset[static_cast<size_t>(g)]);
        for (const auto& chunk : column->chunks()) {
            if (chunk->type_id() != arrow::Type::INT8) {
                error = "the rows' partition column '" + column_name + "' is " + chunk->type()->ToString() +
                        ", not int8";
                return nullptr;
            }
            const auto& values = static_cast<const arrow::Int8Array&>(*chunk);
            for (int64_t i = 0; i < values.length(); ++i, ++row) {
                // A row without a mark is a Train row, as in memory (PartitionValues).
                const int part = values.IsNull(i) ? 0 : static_cast<int>(values.Value(i));
                if (part < 0 || part > 2 || row >= split->bucket.size()) {
                    error = part < 0 || part > 2
                                ? "a row's partition in '" + column_name + "' is " + std::to_string(part) +
                                      ", not 0 (train), 1 (validation) or 2 (test)"
                                : "the partition column '" + column_name + "' holds more rows than the file";
                    return nullptr;
                }
                split->bucket[row] = static_cast<uint8_t>(part);
                ++split->counts[static_cast<size_t>(part)];
            }
        }
    }
    return split;
}

void ParquetArrowBatcher::SetRowSplit(std::shared_ptr<const ParquetRowSplit> split) {
    row_split_ = std::move(split);
    if (!row_split_ || !dataset_) return;
    const size_t phase = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
    assigned_row_groups_.clear();
    const int groups = dataset_->GetNumRowGroups();
    for (int g = 0; g < groups; ++g) {
        const auto begin = static_cast<size_t>(row_split_->group_offset[static_cast<size_t>(g)]);
        const auto end = begin + static_cast<size_t>(dataset_->GetRowGroupSize(g));
        if (std::find(row_split_->bucket.begin() + begin, row_split_->bucket.begin() + end,
                      static_cast<uint8_t>(phase)) != row_split_->bucket.begin() + end)
            assigned_row_groups_.push_back(g);
    }
    num_samples_ = row_split_->counts[phase];
    if (balancing_ && !CountBalanceClasses()) balancing_ = false;
    Reset();
}

void ParquetArrowBatcher::SetClassBalancing(const std::string& mode, const std::string& target, uint32_t seed) {
    if (mode == "none" || split_phase_ != BatcherPhase::Train || !is_training_ || !dataset_) return;
    if (!partition_column_.empty()) {
        spdlog::warn("ParquetArrowBatcher: class balancing is not available with a time-series partition; "
                     "training uses the train split without resampling");
        return;
    }
    if (mode != "oversample" && mode != "undersample" && mode != "weighted_sampler")
        spdlog::warn("ParquetArrowBatcher: unsupported balance_mode='{}'; using oversample", mode);
    balance_mode_ = mode == "undersample" || mode == "weighted_sampler" ? mode : "oversample";
    balance_target_ = target;
    balance_seed_ = seed;
    balance_rng_.seed(static_cast<uint64_t>(seed));
    balancing_ = CountBalanceClasses();
    Reset();
}

bool ParquetArrowBatcher::CountBalanceClasses() {
    balance_ids_.clear();
    balance_classes_.clear();
    // The rows LoadNextRowGroup serves: this split's rows of the assigned groups.
    std::vector<uint32_t> class_of;
    for (const int g : assigned_row_groups_) {
        const auto column = dataset_->ReadRowGroupColumn(g, label_column_);
        if (!column) {
            spdlog::warn("ParquetArrowBatcher: class balancing requested but the label column '{}' could not be "
                         "read; using the unbalanced train split", label_column_);
            return false;
        }
        class_of.clear();
        for (const auto& chunk : column->chunks()) AppendClassIds(*chunk, balance_ids_, class_of);
        if (balance_classes_.size() < balance_ids_.size()) balance_classes_.resize(balance_ids_.size());
        const auto offset = row_split_ ? static_cast<size_t>(row_split_->group_offset[static_cast<size_t>(g)]) : 0;
        for (size_t i = 0; i < class_of.size(); ++i)
            if (!row_split_ || row_split_->bucket[offset + i] == 0) ++balance_classes_[class_of[i]].rows;
    }
    std::vector<size_t> counts;
    for (const auto& entry : balance_classes_)
        if (entry.rows > 0) counts.push_back(static_cast<size_t>(entry.rows));
    if (counts.size() < 2) {
        spdlog::warn("ParquetArrowBatcher: class balancing requested but the train split has fewer than two labels");
        return false;
    }
    spdlog::info("ParquetArrowBatcher: class balancing on disk ({}, target {}): {} classes, {} to {} rows each",
                 balance_mode_, BalanceTargetCount(counts, balance_target_), counts.size(),
                 *std::min_element(counts.begin(), counts.end()), *std::max_element(counts.begin(), counts.end()));
    return true;
}

void ParquetArrowBatcher::StartBalancedEpoch() {
    // A new draw each epoch: from the epoch's seed (BeginEpoch), or the draw
    // continued between epochs; never a count of epochs, which a resumed run
    // could not replay (TAB-20)
    std::vector<size_t> counts;
    uint64_t rows = 0;
    size_t present = 0;
    for (const auto& entry : balance_classes_) {
        if (entry.rows == 0) continue;
        counts.push_back(static_cast<size_t>(entry.rows));
        rows += entry.rows;
        ++present;
    }
    const uint64_t target = BalanceTargetCount(counts, balance_target_);
    uint64_t served = 0;
    uint64_t draws_left = rows;  // weighted_sampler: the epoch keeps its length
    size_t classes_left = present;
    for (auto& entry : balance_classes_) {
        entry.rows_left = entry.rows;
        entry.base = 0;
        entry.extra_left = 0;
        if (entry.rows == 0) continue;
        if (balance_mode_ == "weighted_sampler") {
            // Each draw picks a class uniformly: this class's share of the
            // draws, then each of its rows a uniform share of those.
            entry.extra_left = classes_left == 1
                ? draws_left
                : cyxwiz::portable::Binomial(balance_rng_, draws_left, 1.0 / static_cast<double>(classes_left));
            draws_left -= entry.extra_left;
            --classes_left;
        } else if (balance_mode_ == "undersample") {
            entry.extra_left = std::min(target, entry.rows);
        } else {
            entry.base = target / entry.rows;
            entry.extra_left = target % entry.rows;
        }
        served += entry.base * entry.rows + entry.extra_left;
    }
    num_samples_ = static_cast<size_t>(served);
}

void ParquetArrowBatcher::BalanceGroupRows(ResidentGroup& group) {
    const auto column = group.table ? group.table->GetColumnByName(label_column_) : nullptr;
    if (!column) return;
    std::vector<uint32_t> class_of;
    for (const auto& chunk : column->chunks()) AppendClassIds(*chunk, balance_ids_, class_of);
    std::vector<size_t> repeated;
    repeated.reserve(group.rows.size());
    for (const size_t row : group.rows) {
        if (row >= class_of.size() || class_of[row] >= balance_classes_.size()) continue;
        auto& entry = balance_classes_[class_of[row]];
        if (entry.rows_left == 0) continue;
        uint64_t copies = entry.base;
        if (balance_mode_ == "weighted_sampler") {
            // This row's share of the class's draws left (with replacement).
            const uint64_t mine = entry.rows_left == 1 ? entry.extra_left
                : cyxwiz::portable::Binomial(balance_rng_, entry.extra_left, 1.0 / static_cast<double>(entry.rows_left));
            copies += mine;
            entry.extra_left -= mine;
        } else if (entry.extra_left > 0 &&
                   cyxwiz::portable::Below(balance_rng_, entry.rows_left) < entry.extra_left) {
            // One more copy for exactly extra_left of the class's rows, each
            // row as likely as any other (selection sampling).
            ++copies;
            --entry.extra_left;
        }
        --entry.rows_left;
        repeated.insert(repeated.end(), static_cast<size_t>(copies), row);
    }
    group.rows = std::move(repeated);
}

// -----------------------------------------------------------------------------
// AssignRowGroups - split row groups between train and val by index
// -----------------------------------------------------------------------------

void ParquetArrowBatcher::AssignRowGroups() {
    assigned_row_groups_.clear();
    const int total_groups = dataset_->GetNumRowGroups();
    if (total_groups == 0) return;

    BatcherPhase effective_phase = split_phase_;
    if (val_split_ <= 0.0f && split_phase_ == BatcherPhase::Train && !is_training_) {
        effective_phase = BatcherPhase::Val;
    }
    split_phase_ = effective_phase;

    const float safe_train_split = std::clamp(train_split_, 0.0f, 1.0f);
    const float safe_val_split = std::clamp(val_split_, 0.0f, 1.0f);
    int train_cutoff = static_cast<int>(total_groups * safe_train_split);
    int val_cutoff = total_groups;

    if (safe_val_split > 0.0f) {
        val_cutoff = train_cutoff + static_cast<int>(total_groups * safe_val_split);
        train_cutoff = std::clamp(train_cutoff, 0, total_groups);
        val_cutoff = std::clamp(val_cutoff, train_cutoff, total_groups);
    } else if (safe_train_split >= 1.0f) {
        train_cutoff = total_groups;
    } else if (total_groups >= 2) {
        train_cutoff = std::max(1, std::min(train_cutoff, total_groups - 1));
    } else {
        train_cutoff = total_groups;
    }

    assigned_row_groups_.reserve(total_groups);
    if (!partition_column_.empty()) {
        for (int i = 0; i < total_groups; ++i) assigned_row_groups_.push_back(i);
    } else if (effective_phase == BatcherPhase::Train) {
        for (int i = 0; i < train_cutoff; ++i) assigned_row_groups_.push_back(i);
    } else if (effective_phase == BatcherPhase::Val) {
        for (int i = train_cutoff; i < val_cutoff; ++i) assigned_row_groups_.push_back(i);
    } else {
        for (int i = val_cutoff; i < total_groups; ++i) assigned_row_groups_.push_back(i);
    }
}

// -----------------------------------------------------------------------------
// ShuffleEpochGroupOrder - permute the row group order for the current epoch
// -----------------------------------------------------------------------------

void ParquetArrowBatcher::ShuffleEpochGroupOrder() {
    epoch_group_order_ = assigned_row_groups_;
    if (shuffle_) {
        cyxwiz::portable::Shuffle(epoch_group_order_.begin(), epoch_group_order_.end(), rng_);
    }
}

// -----------------------------------------------------------------------------
// LoadNextRowGroup - load the next row group of the epoch's order into the
// shuffle window (groups with none of this split's rows are passed over)
// -----------------------------------------------------------------------------

bool ParquetArrowBatcher::LoadNextRowGroup() {
    while (current_group_position_ < epoch_group_order_.size()) {
        const int group_idx = epoch_group_order_[current_group_position_++];
        ResidentGroup group;
        group.table = dataset_->ReadRowGroup(group_idx);
        if (!group.table) {
            // Its rows would vanish from every epoch (TOFIX223 0.3b, TAB-18).
            throw std::runtime_error("ParquetArrowBatcher: row group " + std::to_string(group_idx) + " of '" +
                                     dataset_->GetFilePath() + "' could not be read");
        }
        for (int g = 0; g < group_idx; ++g) group.first_row += dataset_->GetRowGroupSize(g);

        // This split's rows of the group, then in a seeded order when shuffling.
        const int64_t rows_in_group = group.table->num_rows();
        group.rows.reserve(static_cast<size_t>(rows_in_group));
        if (!partition_column_.empty()) {
            auto column = group.table->GetColumnByName(partition_column_);
            if (!column || column->num_chunks() == 0) {
                spdlog::warn("ParquetArrowBatcher: partition_column '{}' not found in row group {}",
                             partition_column_, group_idx);
            } else {
                int64_t offset = 0;
                for (int c = 0; c < column->num_chunks(); ++c) {
                    auto chunk = column->chunk(c);
                    const int64_t chunk_len = chunk->length();
                    if (chunk->type_id() != arrow::Type::INT8) {
                        spdlog::warn("ParquetArrowBatcher: partition_column '{}' chunk {} has type {} "
                                     "(expected int8)",
                                     partition_column_, c, chunk->type()->ToString());
                        group.rows.clear();
                        break;
                    }
                    auto arr = std::static_pointer_cast<arrow::Int8Array>(chunk);
                    const int8_t* data = arr->raw_values();
                    for (int64_t i = 0; i < chunk_len; ++i) {
                        if (static_cast<int>(data[i]) == partition_value_) {
                            group.rows.push_back(static_cast<size_t>(offset + i));
                        }
                    }
                    offset += chunk_len;
                }
            }
        } else if (row_split_) {
            const uint8_t phase = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
            const auto offset = static_cast<size_t>(row_split_->group_offset[static_cast<size_t>(group_idx)]);
            for (int64_t i = 0; i < rows_in_group; ++i)
                if (row_split_->bucket[offset + static_cast<size_t>(i)] == phase)
                    group.rows.push_back(static_cast<size_t>(i));
        } else {
            group.rows.resize(static_cast<size_t>(rows_in_group));
            std::iota(group.rows.begin(), group.rows.end(), size_t{0});
        }
        if (balancing_) BalanceGroupRows(group);
        if (group.rows.empty()) continue;
        if (shuffle_) cyxwiz::portable::Shuffle(group.rows.begin(), group.rows.end(), rng_);
        window_rows_left_ += group.rows.size();
        window_.push_back(std::move(group));
        return true;
    }
    return false;
}

void ParquetArrowBatcher::FillWindow() {
    while (window_.size() < window_groups_ && LoadNextRowGroup()) {
    }
}

size_t ParquetArrowBatcher::CountPartitionRowsInGroup(int row_group_idx) const {
    auto table = dataset_->ReadRowGroup(row_group_idx);
    if (!table) {
        throw std::runtime_error("ParquetArrowBatcher: row group " + std::to_string(row_group_idx) + " of '" +
                                 dataset_->GetFilePath() + "' could not be read");
    }
    auto column = table->GetColumnByName(partition_column_);
    if (!column || column->num_chunks() == 0) {
        return 0;
    }

    size_t count = 0;
    for (int c = 0; c < column->num_chunks(); ++c) {
        auto chunk = column->chunk(c);
        if (chunk->type_id() != arrow::Type::INT8) {
            return 0;
        }
        auto arr = std::static_pointer_cast<arrow::Int8Array>(chunk);
        const int8_t* data = arr->raw_values();
        for (int64_t i = 0; i < chunk->length(); ++i) {
            if (static_cast<int>(data[i]) == partition_value_) {
                ++count;
            }
        }
    }
    return count;
}

// -----------------------------------------------------------------------------
// Reset - start a new epoch
// -----------------------------------------------------------------------------

void ParquetArrowBatcher::Reset() {
    const bool training_epoch = pending_epoch_seed_.has_value();  // BeginEpoch, after the split and balancing
    if (pending_epoch_seed_) {
        // The group order restarts from assigned_row_groups_ (canonical); the
        // generator is the only history.
        rng_.seed(static_cast<std::mt19937::result_type>(*pending_epoch_seed_));
        balance_rng_.seed(*pending_epoch_seed_ ^ 0x9E3779B97F4A7C15ull);
        pending_epoch_seed_.reset();
    }
    ShuffleEpochGroupOrder();
    if (balancing_) StartBalancedEpoch();
    current_group_position_ = 0;
    window_.clear();
    window_rows_left_ = 0;
    samples_served_ = 0;
    const size_t groups = assigned_row_groups_.size();
    const int file_groups = dataset_->GetNumRowGroups();
    const uint64_t group_bytes =
        file_groups > 0 ? dataset_->GetInMemoryBytesEstimate() / static_cast<uint64_t>(file_groups) : 0;
    window_groups_ = shuffle_ ? ShuffleWindowParts(DataBudgetBytes(), group_bytes, groups) : 1;
    if (shuffle_ && training_epoch && !window_logged_ && groups > 0) {
        window_logged_ = true;
        spdlog::info("ParquetArrowBatcher: batches mix rows of {} of {} row groups at a time (about {} in memory)",
                     window_groups_, groups, FormatDataBytes(group_bytes * window_groups_));
        WarnSingleClassGroups();
    }

    // Load the window so the first GetNextBatch call has data ready
    FillWindow();
}

// A file sorted by class mixes only as far as the window reaches: with more
// groups than the window, groups that hold one class each are said once.
void ParquetArrowBatcher::WarnSingleClassGroups() const {
    if (label_col_idx_ < 0 || window_groups_ >= assigned_row_groups_.size()) return;
    size_t single = 0;
    for (const int g : assigned_row_groups_)
        if (dataset_->RowGroupHoldsOneValue(g, label_column_)) ++single;
    if (single * 2 < assigned_row_groups_.size()) return;
    spdlog::warn("ParquetArrowBatcher: the label column '{}' holds one class in {} of {} row groups (the file "
                 "looks sorted by class); batches mix {} row groups at a time, so a class can fill many batches "
                 "in a row. Shuffle the rows before saving the file, or raise the data budget.",
                 label_column_, single, assigned_row_groups_.size(), window_groups_);
}

// -----------------------------------------------------------------------------
// IsEpochComplete
// -----------------------------------------------------------------------------

bool ParquetArrowBatcher::IsEpochComplete() const {
    const size_t effective_samples = drop_last_ && batch_size_ > 0
        ? (num_samples_ / batch_size_) * batch_size_
        : num_samples_;
    if (samples_served_ >= effective_samples) return true;
    // Also complete when the window is empty and no group is left to load
    return window_rows_left_ == 0 && current_group_position_ >= epoch_group_order_.size();
}

// -----------------------------------------------------------------------------
// GetNumBatches
// -----------------------------------------------------------------------------

size_t ParquetArrowBatcher::GetNumBatches() const {
    if (batch_size_ == 0 || num_samples_ == 0) return 0;
    if (drop_last_) return num_samples_ / batch_size_;
    return (num_samples_ + batch_size_ - 1) / batch_size_;
}

// -----------------------------------------------------------------------------
// Preprocessing setters (same semantics as ArrowDatasetBatcher)
// -----------------------------------------------------------------------------

void ParquetArrowBatcher::SetNormalization(float mean, float std_dev) {
    normalize_ = true;
    norm_mean_ = mean;
    norm_std_ = (std_dev != 0.0f) ? std_dev : 1.0f;
}

void ParquetArrowBatcher::SetOneHotEncoding(size_t num_classes) {
    one_hot_ = true;
    num_classes_ = num_classes;
}

// -----------------------------------------------------------------------------
// GetNextBatch - the heavy lift
//
// Fills up a batch of batch_size samples by pulling rows from the current
// row group, advancing to the next group when needed, and converting each
// cell to float32. When the batch buffer is full (or the epoch ends with a
// partial batch), materializes the Tensor and returns.
// -----------------------------------------------------------------------------

// Empty feature or label cells refuse the run, as on the in-memory path. The
// counts come from the file's row-group statistics, so no data is read; NaN
// in a float column is not in them and shows as a non-finite loss instead.
void ParquetArrowBatcher::RefuseMissingValues() const {
    if (missing_values_checked_ || !dataset_) return;
    const auto schema = dataset_->GetSchema();
    if (!schema) return;
    std::vector<MissingColumn> columns;
    const auto add = [&](int col, bool label) {
        if (col < 0 || col >= schema->num_fields()) return;
        const std::string& name = schema->field(col)->name();
        const int64_t nulls = dataset_->NullCount(name);
        if (nulls < 0) {
            spdlog::warn("ParquetArrowBatcher: the file has no null count for column '{}'; its empty cells "
                         "are not checked before training", name);
            return;
        }
        MissingColumn c;
        c.name = name;
        c.rows = nulls;
        c.label = label;
        c.text = IsTextArrowType(schema->field(col)->type()->id());
        columns.push_back(std::move(c));
    };
    for (const int col : feature_cols_) add(col, false);
    for (const int col : label_col_indices_) add(col, true);
    ThrowIfMissingValues("ParquetArrowBatcher", columns, dataset_->GetNumRows());
    missing_values_checked_ = true;
}

Batch ParquetArrowBatcher::GetNextBatch() {
    Batch batch;
    batch.size = 0;

    if (IsEpochComplete()) {
        return batch;
    }
    RefuseMissingValues();

    // Each row of the batch is drawn at random from all the rows left in the
    // window (without shuffle: the one resident group, in order). A group the
    // draw drains leaves the window for the next one of the epoch's order; the
    // batch keeps its table until its rows are read.
    struct Source {
        std::shared_ptr<arrow::Table> table;
        std::vector<size_t> rows;   // local rows, in the order drawn
        std::vector<size_t> slots;  // each one's place in the batch
    };
    std::vector<Source> sources;
    const size_t capacity = batch_size_;
    size_t rows_filled = 0;
    while (rows_filled < capacity && window_rows_left_ > 0) {
        size_t pick = shuffle_ ? static_cast<size_t>(cyxwiz::portable::Below(rng_, window_rows_left_)) : 0;
        size_t g = 0;
        while (pick >= window_[g].Left()) {
            pick -= window_[g].Left();
            ++g;
        }
        ResidentGroup& group = window_[g];
        const size_t local = group.rows[group.cursor++];
        --window_rows_left_;
        auto source = std::find_if(sources.begin(), sources.end(),
                                   [&](const Source& s) { return s.table == group.table; });
        if (source == sources.end()) {
            sources.push_back({group.table, {}, {}});
            source = sources.end() - 1;
        }
        source->rows.push_back(local);
        source->slots.push_back(rows_filled);
        batch.row_ids.push_back(group.first_row + static_cast<int64_t>(local));
        ++rows_filled;
        if (group.Left() == 0) {
            window_.erase(window_.begin() + static_cast<std::ptrdiff_t>(g));
            LoadNextRowGroup();
        }
    }

    // If we filled zero rows, the epoch is over and there's no partial batch
    // to return.
    if (rows_filled == 0) {
        return batch;
    }
    samples_served_ += rows_filled;

    // The rows are read a group at a time (one typed pass per column), then
    // put in the order they were drawn.
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    std::vector<float> batch_data(rows_filled * num_features_, 0.0f);
    std::vector<int> batch_labels(rows_filled, 0);
    std::vector<float> batch_labels_float(scalar_label_mode_ ? rows_filled * regression_target_width : 0, 0.0f);
    std::vector<size_t> slot_of;  // read position -> place in the batch
    slot_of.reserve(rows_filled);
    for (const Source& source : sources) {
        FillRows(*source.table, source.rows.data(), source.rows.size(), slot_of.size(), batch_data, batch_labels,
                 batch_labels_float);
        slot_of.insert(slot_of.end(), source.slots.begin(), source.slots.end());
    }
    bool in_order = true;
    for (size_t i = 0; i < slot_of.size() && in_order; ++i) in_order = slot_of[i] == i;
    if (!in_order) {
        const auto place = [&](auto& values, size_t width) {
            auto placed = values;
            for (size_t i = 0; i < slot_of.size(); ++i)
                std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(i * width), width,
                            placed.begin() + static_cast<std::ptrdiff_t>(slot_of[i] * width));
            values = std::move(placed);
        };
        place(batch_data, num_features_);
        place(batch_labels, 1);
        if (scalar_label_mode_) place(batch_labels_float, regression_target_width);
    }

    FinishBatch(batch, rows_filled, batch_data, batch_labels, batch_labels_float);
    batch.last = IsEpochComplete();
    return batch;
}

// Rows `local_rows` (n of them) of a loaded row group into the batch buffers
// from row `dst`: the feature columns, the label, the regression targets.
void ParquetArrowBatcher::FillRows(const arrow::Table& table, const size_t* local_rows, size_t n, size_t dst,
                                   std::vector<float>& batch_data, std::vector<int>& batch_labels,
                                   std::vector<float>& batch_labels_float) const {
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    const int num_cols_in_table = table.num_columns();
    const int64_t num_rows = table.num_rows();
    const std::vector<int64_t> rows(local_rows, local_rows + n);
    // Every column goes through the one typed reader, for any chunking (TOFIX223
    // 0.3b, TAB-18: a chunked column, a uint64 column or an unread type was
    // left 0). Types are checked here, before the workers: a throw inside one
    // ends the process.
    RequireNumberColumns("ParquetArrowBatcher", table, feature_cols_, "feature");

    auto process_feature_range = [&](size_t feat_begin, size_t feat_end) {
        for (size_t feat_idx = feat_begin; feat_idx < feat_end; ++feat_idx) {
            const int col_idx = feature_cols_[feat_idx];
            if (col_idx < 0 || col_idx >= num_cols_in_table) continue;
            GatherNumberColumn(*table.column(col_idx), rows.data(), n, num_rows,
                               batch_data.data() + dst * num_features_ + feat_idx, num_features_);
        }
    };

    if (num_workers_ > 1 && feature_cols_.size() > 1) {
        size_t worker_count = std::min(static_cast<size_t>(num_workers_), feature_cols_.size());
        size_t chunk_size = (feature_cols_.size() + worker_count - 1) / worker_count;
        std::vector<std::thread> workers;
        workers.reserve(worker_count);

        for (size_t worker = 0; worker < worker_count; ++worker) {
            size_t begin = worker * chunk_size;
            size_t end = std::min(feature_cols_.size(), begin + chunk_size);
            if (begin >= end) break;
            workers.emplace_back(process_feature_range, begin, end);
        }

        for (auto& worker : workers) {
            worker.join();
        }
    } else {
        process_feature_range(0, feature_cols_.size());
    }

    // NaN in a float column is a missing value, as on the in-memory path. The
    // file's statistics count no NaN, so the rows are checked as they are
    // read, here on the calling thread after the workers.
    std::vector<MissingColumn> nan_columns;
    const auto count_nan = [&](int col, const float* first, size_t stride, bool label) {
        if (col < 0 || col >= num_cols_in_table) return;
        const auto id = table.schema()->field(col)->type()->id();
        if (id != arrow::Type::FLOAT && id != arrow::Type::DOUBLE) return;
        int64_t nans = 0;
        for (size_t b = 0; b < n; ++b)
            if (std::isnan(first[b * stride])) ++nans;
        if (nans > 0) nan_columns.push_back({table.schema()->field(col)->name(), nans, label, true, nans, false});
    };
    for (size_t f = 0; f < feature_cols_.size(); ++f)
        count_nan(feature_cols_[f], batch_data.data() + dst * num_features_ + f, num_features_, false);
    const auto refuse_nan = [&] {
        ThrowIfMissingValues("ParquetArrowBatcher", nan_columns, dataset_ ? dataset_->GetNumRows() : -1);
    };

    // The label of the same rows, then any further regression targets.
    if (label_col_idx_ < 0 || label_col_idx_ >= num_cols_in_table) {
        refuse_nan();
        return;
    }
    const auto& label = *table.column(label_col_idx_);
    const auto label_type = label.type()->id();
    if (label_type == arrow::Type::STRING || label_type == arrow::Type::LARGE_STRING) {
        // Text class labels through the shared vocabulary. A text it does not
        // hold is no class: refused (it was trained as class 0).
        std::vector<int64_t> starts;
        int64_t start = 0;
        for (const auto& chunk : label.chunks()) {
            starts.push_back(start);
            start += chunk->length();
        }
        int64_t missing_labels = 0;  // empty cells and empty texts: missing labels, refused below
        for (size_t b = 0; b < n; ++b) {
            const int64_t row = rows[b];
            if (row < 0 || row >= num_rows) continue;
            const size_t c =
                static_cast<size_t>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin()) - 1;
            const auto& chunk = *label.chunk(static_cast<int>(c));
            const int64_t local = row - starts[c];
            if (chunk.IsNull(local)) {
                ++missing_labels;
                continue;
            }
            const std::string value =
                label_type == arrow::Type::STRING
                    ? std::string(static_cast<const arrow::StringArray&>(chunk).GetView(local))
                    : std::string(static_cast<const arrow::LargeStringArray&>(chunk).GetView(local));
            if (value.empty()) {
                ++missing_labels;
                continue;
            }
            const int32_t index = label_vocabulary_ ? label_vocabulary_->IndexOf(value) : -1;
            if (index < 0) {
                throw std::runtime_error("ParquetArrowBatcher: label '" + value + "' in column '" +
                                         table.schema()->field(label_col_idx_)->name() +
                                         "' is not one of the training classes");
            }
            // The class number in every label form: a scalar target (BCE)
            // reads it as a float, as the table encoded in memory gives it.
            if (scalar_label_mode_) {
                batch_labels_float[(dst + b) * regression_target_width] = static_cast<float>(index);
            } else {
                batch_labels[dst + b] = index;
            }
        }
        if (missing_labels > 0)
            nan_columns.push_back({table.schema()->field(label_col_idx_)->name(), missing_labels, true, true, 0, true});
    } else {
        RequireNumberColumns("ParquetArrowBatcher", table, {label_col_idx_}, "label", /*allow_bool=*/true);
        std::vector<float> values(n, 0.0f);
        GatherNumberColumn(label, rows.data(), n, num_rows, values.data(), 1);
        count_nan(label_col_idx_, values.data(), 1, true);
        refuse_nan();
        for (size_t b = 0; b < n; ++b) {
            if (scalar_label_mode_) {
                batch_labels_float[(dst + b) * regression_target_width] = values[b];
            } else {
                batch_labels[dst + b] = ClassLabelFromValue(values[b]);
            }
        }
    }

    if (scalar_label_mode_ && label_col_indices_.size() > 1) {
        const std::vector<int> targets(label_col_indices_.begin() + 1, label_col_indices_.end());
        RequireNumberColumns("ParquetArrowBatcher", table, targets, "target");
        for (size_t target = 1; target < label_col_indices_.size(); ++target) {
            const int column_index = label_col_indices_[target];
            if (column_index < 0 || column_index >= num_cols_in_table) continue;
            GatherNumberColumn(*table.column(column_index), rows.data(), n, num_rows,
                               batch_labels_float.data() + dst * regression_target_width + target,
                               regression_target_width);
            count_nan(column_index, batch_labels_float.data() + dst * regression_target_width + target,
                      regression_target_width, true);
        }
    }
    refuse_nan();
}

// The filled rows as the batch: Normalize, the feature tensor and the label
// form.
void ParquetArrowBatcher::FinishBatch(Batch& batch, size_t rows_filled, std::vector<float>& batch_data,
                                      const std::vector<int>& batch_labels,
                                      const std::vector<float>& batch_labels_float) const {
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    // Apply normalization in place if enabled
    if (normalize_ && norm_std_ != 0.0f) {
        const size_t n = rows_filled * num_features_;
        for (size_t i = 0; i < n; ++i) {
            batch_data[i] = (batch_data[i] - norm_mean_) / norm_std_;
        }
    }

    // Materialize the feature tensor
    std::vector<size_t> data_shape = {rows_filled, num_features_};
    batch.data = HostBatchTensor(kUploader, "features", data_shape, batch_data.data());

    // Materialize scalar float, one-hot, or index labels.
    if (scalar_label_mode_ && label_col_idx_ >= 0) {
        std::vector<size_t> label_shape = {
            rows_filled, regression_target_width};
        batch.labels = HostBatchTensor(kUploader, "labels", label_shape, batch_labels_float.data());
    } else if (class_index_label_mode_ && label_col_idx_ >= 0) {
        std::vector<size_t> label_shape = {rows_filled};
        batch.labels = HostBatchTensor(kUploader, "labels", label_shape, batch_labels.data(), DataType::Int32);
    } else if (one_hot_ && label_col_idx_ >= 0) {
        std::vector<float> onehot(rows_filled * num_classes_, 0.0f);
        for (size_t i = 0; i < rows_filled; ++i) {
            const int lbl = batch_labels[i];
            CheckClassLabelInWidth("ParquetArrowBatcher", lbl, num_classes_);
            onehot[i * num_classes_ + static_cast<size_t>(lbl)] = 1.0f;
        }
        std::vector<size_t> label_shape = {rows_filled, num_classes_};
        batch.labels = HostBatchTensor(kUploader, "labels", label_shape, onehot.data());
    } else if (label_col_idx_ >= 0) {
        std::vector<float> label_floats(rows_filled, 0.0f);
        for (size_t i = 0; i < rows_filled; ++i) {
            label_floats[i] = static_cast<float>(batch_labels[i]);
        }
        std::vector<size_t> label_shape = {rows_filled};
        batch.labels = HostBatchTensor(kUploader, "labels", label_shape, label_floats.data());
    }

    batch.size = rows_filled;
}

size_t ParquetArrowBatcher::SourceSampleCount() const {
    return dataset_ ? static_cast<size_t>(dataset_->GetNumRows()) : 0;
}

std::optional<Batch> ParquetArrowBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (!dataset_ || indices.empty()) return std::nullopt;
    const size_t total = static_cast<size_t>(dataset_->GetNumRows());
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    std::vector<float> batch_data(indices.size() * num_features_, 0.0f);
    std::vector<int> batch_labels(indices.size(), 0);
    std::vector<float> batch_labels_float(scalar_label_mode_ ? indices.size() * regression_target_width : 0, 0.0f);
    Batch batch;
    int loaded_group = -1;
    std::shared_ptr<arrow::Table> table;
    int64_t group_first = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        const size_t index = indices[i];
        if (index >= total)
            throw std::out_of_range("row " + std::to_string(index) + " is outside the " + std::to_string(total) +
                                    " rows");
        // The row group that holds the row, read once for consecutive rows.
        int group = 0;
        int64_t first = 0;
        while (group + 1 < dataset_->GetNumRowGroups() &&
               first + dataset_->GetRowGroupSize(group) <= static_cast<int64_t>(index))
            first += dataset_->GetRowGroupSize(group++);
        if (group != loaded_group) {
            table = dataset_->ReadRowGroup(group);
            if (!table) throw std::runtime_error("row group " + std::to_string(group) + " could not be read");
            loaded_group = group;
            group_first = first;
        }
        const size_t local = index - static_cast<size_t>(group_first);
        FillRows(*table, &local, 1, i, batch_data, batch_labels, batch_labels_float);
        batch.row_ids.push_back(static_cast<int64_t>(index));
    }
    FinishBatch(batch, indices.size(), batch_data, batch_labels, batch_labels_float);
    return batch;
}

// The Train rows of the assigned row groups, as LoadNextRowGroup serves
// them: the row split's Train bucket, or the partition column's 0. Only the
// label (and partition) column is read.
std::optional<std::vector<size_t>> ParquetArrowBatcher::TrainClassCounts() const {
    if (split_phase_ != BatcherPhase::Train || !is_training_ || !dataset_ || label_col_idx_ < 0 ||
        (!partition_column_.empty() && partition_value_ != 0))
        return std::nullopt;
    // Empty labels are refused with their own message, not counted as no class.
    RefuseMissingValues();
    const std::string label_name = dataset_->GetSchema()->field(label_col_idx_)->name();
    std::vector<size_t> counts;
    std::vector<int64_t> classes;
    std::vector<int8_t> parts;
    int64_t missing = 0;
    for (const int g : assigned_row_groups_) {
        const auto labels = dataset_->ReadRowGroupColumn(g, label_name);
        if (!labels) return std::nullopt;
        classes.clear();
        for (const auto& chunk : labels->chunks())
            if (!AppendLabelClasses(*chunk, label_vocabulary_.get(), classes)) return std::nullopt;
        parts.clear();
        if (!partition_column_.empty()) {
            const auto column = dataset_->ReadRowGroupColumn(g, partition_column_);
            if (!column) return std::nullopt;
            for (const auto& chunk : column->chunks()) {
                if (chunk->type_id() != arrow::Type::INT8) return std::nullopt;
                const auto& values = static_cast<const arrow::Int8Array&>(*chunk);
                for (int64_t i = 0; i < values.length(); ++i) parts.push_back(values.IsNull(i) ? -1 : values.Value(i));
            }
            if (parts.size() != classes.size()) return std::nullopt;
        }
        const size_t offset = row_split_ ? static_cast<size_t>(row_split_->group_offset[static_cast<size_t>(g)]) : 0;
        for (size_t i = 0; i < classes.size(); ++i) {
            if (row_split_ && (offset + i >= row_split_->bucket.size() || row_split_->bucket[offset + i] != 0)) continue;
            if (!parts.empty() && parts[i] != 0) continue;
            if (classes[i] == kMissingLabelClass) {
                ++missing;
                continue;
            }
            // A negative class (a -1 / +1 label, an unknown text) has no output:
            // the class-range refusal, as at the first batch.
            if (!CountClass(counts, classes[i]))
                ThrowNegativeClassLabel("ParquetArrowBatcher", classes[i]);
        }
    }
    // A Train row without a class (an empty cell or an empty text) is a
    // missing label: the same refusal as at the first batch, not a class
    // count that leaves it out.
    if (missing > 0) {
        const auto type = dataset_->GetSchema()->field(label_col_idx_)->type()->id();
        // Counted in the Train rows only, out of the whole file's rows.
        ThrowIfMissingValues("ParquetArrowBatcher",
                             {{label_name, missing, true, true, 0, IsTextArrowType(type)}}, dataset_->GetNumRows());
    }
    return counts;
}

std::optional<BatcherPhase> ParquetArrowBatcher::SourceSamplePart(size_t index) const {
    // This batcher holds one part: the row is in it when its row group is
    // assigned here and, with a row split, its bucket is this part's.
    if (!dataset_ || index >= static_cast<size_t>(dataset_->GetNumRows())) return std::nullopt;
    int group = 0;
    int64_t first = 0;
    while (group + 1 < dataset_->GetNumRowGroups() &&
           first + dataset_->GetRowGroupSize(group) <= static_cast<int64_t>(index))
        first += dataset_->GetRowGroupSize(group++);
    if (std::find(assigned_row_groups_.begin(), assigned_row_groups_.end(), group) == assigned_row_groups_.end())
        return std::nullopt;
    if (!partition_column_.empty()) return std::nullopt;  // a partition column's value is not read here
    if (row_split_) {
        const uint8_t phase = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
        if (index >= row_split_->bucket.size() || row_split_->bucket[index] != phase) return std::nullopt;
    }
    return split_phase_;
}


} // namespace cyxwiz
