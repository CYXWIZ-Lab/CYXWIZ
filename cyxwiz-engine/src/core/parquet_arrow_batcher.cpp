#include "parquet_arrow_batcher.h"
#include "sample_transform_history.h"
#include "batch_uploads.h"

#include "data_budget.h"
#include "label_column_resolver.h"
#include "label_vocabulary.h"
#include "class_label_range.h"
#include "file_order_split.h"
#include "missing_values.h"
#include "time_to_event_target.h"
#include "feature_column_gather.h"
#include "class_balance.h"
#include "split_partitioning.h"
#include "table_row_facts.h"
#include "cyxwiz/portable_random.h"
#include "node_executors/text_column_utils.h"

#include <arrow/array.h>
#include <arrow/chunked_array.h>
#include <arrow/compute/api.h>
#include <arrow/table.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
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
    std::shared_ptr<const LabelPolicy> label_policy)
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
      label_policy_(std::move(label_policy)) {

    if (!dataset_) {
        spdlog::error("ParquetArrowBatcher: null dataset");
        return;
    }

    InitializeColumns();
    AssignRowGroups();

    // Count total samples in our assigned groups. Time-series materialized
    // tables use an internal partition column, so count only matching rows.
    for (int g : assigned_row_groups_) {
        part_rows_ += partition_column_.empty()
            ? static_cast<size_t>(dataset_->GetRowGroupSize(g))
            : CountPartitionRowsInGroup(g);
    }
    num_samples_ = part_rows_;
    read_groups_ = assigned_row_groups_;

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

    feature_cols_.clear();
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
        // Text class labels need the run's label policy; reading them as
        // numbers trained every row as class 0 (TOFIX145).
        if (IsTextLabelType(*schema->field(label_col_idx_)->type()) && !label_policy_) {
            throw std::invalid_argument("ParquetArrowBatcher: label column '" +
                                        schema->field(label_col_idx_)->name() +
                                        "' holds text; a text label needs the run's label policy");
        }
    }

    SelectFeatureColumns();
}

void ParquetArrowBatcher::SelectFeatureColumns() {
    const auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    feature_cols_ = NumericBatchFeatureColumns(schema, label_col_indices_, partition_column_, excluded_columns_);
    num_features_ = feature_cols_.size();
}

std::vector<std::string> ParquetArrowBatcher::FeatureColumnNames() const {
    std::vector<std::string> names;
    const auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    if (!schema) return names;
    for (const int i : feature_cols_) names.push_back(schema->field(i)->name());
    return names;
}

void ParquetArrowBatcher::ExcludeColumns(const std::vector<std::string>& names) {
    auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    if (names.empty() || !schema) return;
    std::vector<std::string> removed;
    for (const std::string& name : names) {
        const int index = schema->GetFieldIndex(name);
        if (index < 0) continue;
        if (std::find(feature_cols_.begin(), feature_cols_.end(), index) == feature_cols_.end()) continue;
        excluded_columns_.push_back(name);
        removed.push_back(name);
    }
    if (removed.empty()) return;
    SelectFeatureColumns();
    std::string list;
    for (const auto& name : removed) list += (list.empty() ? "" : ", ") + name;
    spdlog::info("ParquetArrowBatcher: {} column(s) kept out of the features by their roles ({}); {} feature columns",
                 removed.size(), list, num_features_);
}

void ParquetArrowBatcher::SetTargetColumns(size_t width, const std::string& event_column) {
    if (width < 1) {
        throw std::invalid_argument(
            "ParquetArrowBatcher regression target width must be at least 1");
    }
    auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    if (!schema || label_col_idx_ < 0) {
        throw std::invalid_argument(
            "ParquetArrowBatcher cannot configure regression targets without a primary target");
    }

    label_col_indices_.clear();
    label_col_indices_.push_back(label_col_idx_);
    for (size_t target = 1; target < width; ++target) {
        // A time-to-event target's second column is its event column.
        const bool event = target == 1 && !event_column.empty();
        const std::string name = event ? event_column : label_column_ + "_" + std::to_string(target);
        const int index = schema->GetFieldIndex(name);
        if (index < 0) {
            throw std::invalid_argument(
                event ? "ParquetArrowBatcher: the event column '" + name + "' is not in the table"
                      : "ParquetArrowBatcher missing ordered regression target column '" + name + "'");
        }
        label_col_indices_.push_back(index);
    }

    SelectFeatureColumns();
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

// The key of the empty cells' class.
std::string NullClassKey() { return std::string("\0null", 5); }

// The class of each row of one chunk as a small id (ids assigned in order of
// first appearance); a row with no value (null, or NaN in a float column) is
// one class of its own, as in memory (ClassIdsOfColumn).
void AppendClassIds(const arrow::Array& chunk, std::unordered_map<std::string, uint32_t>& ids,
                    std::vector<uint32_t>& out) {
    const auto id_of = [&ids](std::string key) {
        const auto it = ids.find(key);
        if (it != ids.end()) return it->second;
        const auto id = static_cast<uint32_t>(ids.size());
        ids.emplace(std::move(key), id);
        return id;
    };
    const auto type = chunk.type_id();
    for (int64_t i = 0; i < chunk.length(); ++i) {
        if (chunk.IsNull(i) ||
            (type == arrow::Type::DOUBLE && std::isnan(static_cast<const arrow::DoubleArray&>(chunk).Value(i))) ||
            (type == arrow::Type::FLOAT && std::isnan(static_cast<const arrow::FloatArray&>(chunk).Value(i)))) {
            out.push_back(id_of(NullClassKey()));
            continue;
        }
        switch (type) {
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

// A split over the file's rows with nothing assigned yet: each row group's
// first row, and one bucket per row.
std::shared_ptr<ParquetRowSplit> UnassignedRowSplit(const ParquetBackedDataset& dataset) {
    auto split = std::make_shared<ParquetRowSplit>();
    split->group_offset.reserve(dataset.GetNumRowGroups());
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g)
        split->group_offset.push_back(dataset.GetRowGroupFirstRow(g));
    split->bucket.resize(static_cast<size_t>(dataset.GetNumRows()));
    return split;
}

}  // namespace

std::shared_ptr<const ParquetRowSplit> BuildParquetRowSplit(const ParquetBackedDataset& dataset,
                                                            const std::string& stratify_column,
                                                            const std::array<double, 3>& ratios,
                                                            bool shuffle, uint32_t seed,
                                                            std::string& error, bool quantile_bins,
                                                            bool whole_classes, bool missing_is_group) {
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
    // A continuous target (owner Q19): each row's quantile bin, the bin
    // edges read first from the same rows the in-memory split reads them.
    std::vector<double> group_values;
    const auto values_of_group = [&](int g) -> bool {
        group_values.clear();
        const auto column = dataset.ReadRowGroupColumn(g, stratify_column);
        if (!column) {
            error = "could not read the column '" + stratify_column + "' to split the rows";
            return false;
        }
        if (!arrow::is_integer(column->type()->id()) && !arrow::is_floating(column->type()->id())) {
            error = "stratified split by quantile bins needs a number column; '" + stratify_column + "' holds " +
                    column->type()->ToString();
            return false;
        }
        const auto cast = arrow::compute::Cast(column, arrow::float64());
        if (!cast.ok()) {
            error = "could not read the column '" + stratify_column + "' as numbers to split the rows";
            return false;
        }
        for (const auto& chunk : cast->chunked_array()->chunks()) {
            const auto doubles = std::static_pointer_cast<arrow::DoubleArray>(chunk);
            for (int64_t i = 0; i < doubles->length(); ++i) {
                const double value = doubles->IsNull(i) ? std::numeric_limits<double>::quiet_NaN() : doubles->Value(i);
                if (std::isnan(value) && !missing_is_group) {
                    error = "stratified split requires labels that are numbers, not empty or NaN: the column '" +
                            stratify_column + "' has an empty or NaN cell";
                    return false;
                }
                group_values.push_back(value);
            }
        }
        return true;
    };
    std::optional<QuantileBins> bins;
    // The edges come from the rows that have a value, and how many these are
    // sets the stride: a file with gaps is read once more.
    for (auto valued = static_cast<size_t>(rows); quantile_bins && !bins;) {
        const size_t stride = QuantileBins::SampleStride(valued);
        std::vector<double> sample;
        size_t seen = 0;
        for (int g = 0; g < groups; ++g) {
            if (!values_of_group(g)) return nullptr;
            for (const double value : group_values)
                if (!std::isnan(value) && seen++ % stride == 0) sample.push_back(value);
        }
        if (seen == valued) bins = QuantileBins::FromSample(std::move(sample), valued);
        valued = seen;
    }
    const auto classes_of_group = [&](int g) -> bool {
        class_of.clear();
        if (bins) {
            if (!values_of_group(g)) return false;
            for (const double value : group_values)
                class_of.push_back(std::isnan(value) ? static_cast<uint32_t>(bins->Count()) : bins->BinOf(value));
            // Every bin up to the highest is a class (an empty one counts 0).
            for (const uint32_t id : class_of)
                while (ids.size() <= id) ids.emplace(std::to_string(ids.size()), static_cast<uint32_t>(ids.size()));
            return true;
        }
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

    if (whole_classes) {
        // Each class whole in one part (AssignGroupParts), numbered in order
        // of first appearance as a table in memory is.
        if (ids.count(NullClassKey())) {
            error = EmptyClassCellsRefusal(stratify_column);
            return nullptr;
        }
        std::vector<SplitGroup> classes;
        for (size_t c = 0; c < class_rows.size(); ++c) classes.push_back({static_cast<int64_t>(c), c, class_rows[c]});
        const GroupParts parts = AssignGroupParts(classes, static_cast<float>(ratios[0]), static_cast<float>(ratios[1]),
                                                  static_cast<float>(ratios[2]), shuffle, seed);
        error = WholeClassesRefusal(classes.size(), parts.asked, "the label column '" + stratify_column + "'");
        if (!error.empty()) return nullptr;
        split->classes = parts.groups;
        for (int g = 0; g < groups; ++g) {
            if (!classes_of_group(g)) return nullptr;
            const auto offset = static_cast<size_t>(split->group_offset[static_cast<size_t>(g)]);
            for (size_t i = 0; i < class_of.size(); ++i) {
                const auto bucket = static_cast<uint8_t>(parts.part_of[class_of[i]]);
                split->bucket[offset + i] = bucket;
                ++split->counts[bucket];
            }
        }
        return split;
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

std::shared_ptr<const ParquetRowSplit> BuildParquetGroupSplit(const ParquetBackedDataset& dataset, const std::string& group_column,
                                                              const std::array<double, 3>& ratios, bool shuffle, uint32_t seed,
                                                              std::string& error) {
    auto split = UnassignedRowSplit(dataset);
    const int row_groups = dataset.GetNumRowGroups();
    SplitGroupCells cells(group_column);
    std::vector<uint32_t> group_of;
    arrow::Status read = arrow::Status::OK();
    for (int g = 0; g < row_groups && read.ok(); ++g) {
        group_of.clear();
        read = cells.Add(dataset.ReadRowGroupColumn(g, group_column), group_of);
    }
    if (read.ok()) read = cells.Problem();
    if (!read.ok()) {
        error = read.message();
        return nullptr;
    }
    const std::vector<SplitGroup> groups = cells.Groups();
    const GroupParts parts = AssignGroupParts(groups, static_cast<float>(ratios[0]), static_cast<float>(ratios[1]), static_cast<float>(ratios[2]), shuffle, seed);
    if (!split->bucket.empty()) error = GroupsRefusal(group_column, groups.size(), parts.asked);
    if (!error.empty()) return nullptr;
    split->classes = parts.groups;
    for (int g = 0; g < row_groups; ++g) {
        group_of.clear();
        if (const auto again = cells.Again(dataset.ReadRowGroupColumn(g, group_column), group_of); !again.ok()) {
            error = again.message();
            return nullptr;
        }
        const auto first = static_cast<size_t>(split->group_offset[static_cast<size_t>(g)]);
        for (size_t i = 0; i < group_of.size(); ++i) {
            const auto bucket = static_cast<uint8_t>(parts.part_of[group_of[i]]);
            split->bucket[first + i] = bucket;
            ++split->counts[bucket];
        }
    }
    return split;
}

std::string GroupsAcrossClasses(const ParquetBackedDataset& dataset, const std::string& label_column, const std::string& group_column) {
    SplitGroupCells cells(group_column);
    std::unordered_map<std::string, uint32_t> ids;
    std::vector<uint32_t> group_of, class_of;
    std::vector<int64_t> seen;
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g) {
        group_of.clear();
        class_of.clear();
        if (const auto read = cells.Add(dataset.ReadRowGroupColumn(g, group_column), group_of); !read.ok()) return read.message();
        const auto labels = dataset.ReadRowGroupColumn(g, label_column);
        if (!labels) return "could not read the column '" + label_column + "' to split the rows";
        for (const auto& chunk : labels->chunks()) AppendClassIds(*chunk, ids, class_of);
        if (!OneValueAGroup(group_of, class_of, seen)) return GroupAcrossClassesRefusal(group_column);
    }
    const auto problem = cells.Problem();
    return problem.ok() ? std::string() : problem.message();
}

std::string MarksPartGroups(const ParquetBackedDataset& dataset, const std::string& group_column, const ParquetRowSplit& marks) {
    if (dataset.GetSchema()->GetFieldIndex(group_column) < 0) return {};
    SplitGroupCells cells(group_column);
    std::vector<uint32_t> group_of, part_of;
    std::vector<int64_t> seen;
    auto mark = marks.bucket.begin();
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g) {
        group_of.clear();
        if (const auto read = cells.Add(dataset.ReadRowGroupColumn(g, group_column), group_of); !read.ok()) return read.message();
        part_of.assign(mark, mark + static_cast<std::ptrdiff_t>(group_of.size()));
        mark += static_cast<std::ptrdiff_t>(group_of.size());
        if (!OneValueAGroup(group_of, part_of, seen)) return MarksPartGroupRefusal(group_column);
    }
    const auto problem = cells.Problem();
    return problem.ok() ? std::string() : problem.message();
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
    num_samples_ = part_rows_ = row_split_->counts[phase];
    read_groups_ = assigned_row_groups_;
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
    // The rows LoadNextRowGroup serves.
    std::vector<uint32_t> class_of;
    std::string problem;
    for (const int g : read_groups_) {
        const auto column = dataset_->ReadRowGroupColumn(g, label_column_);
        if (!column) {
            spdlog::warn("ParquetArrowBatcher: class balancing requested but the label column '{}' could not be "
                         "read; using the unbalanced train split", label_column_);
            return false;
        }
        class_of.clear();
        for (const auto& chunk : column->chunks()) AppendClassIds(*chunk, balance_ids_, class_of);
        if (balance_classes_.size() < balance_ids_.size()) balance_classes_.resize(balance_ids_.size());
        for (const size_t row : UsedRowsOfGroup(g, static_cast<int64_t>(class_of.size()), nullptr, problem))
            ++balance_classes_[class_of[row]].rows;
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

void ParquetArrowBatcher::SetLoader(const RowOrderSettings& settings) {
    const LoaderSettings& loader = settings.loader;
    if (!dataset_) return;
    if (loader.rows_per_class > 0)
        throw std::invalid_argument("Rows per class takes the rows of each batch from the whole table, and this table is "
                                    "read from disk a part at a time: raise the data budget so that it is kept in "
                                    "memory, or set Rows per class to 0.");
    if (loader.batch_by == LoaderSettings::CountBy::Length)
        throw std::invalid_argument("Count by is Length, and the rows of a table on disk are read without a length: "
                                    "set Count by to Rows.");
    batch_size_ = static_cast<size_t>(std::max(1, settings.batch_size));
    shuffle_ = settings.shuffle;
    one_batch_ = loader.rows == LoaderSettings::Rows::OneBatch;
    SetDropLast(settings.drop_last);
    views_ = static_cast<size_t>(std::max(1, loader.views_per_row));
    batches_per_epoch_ = static_cast<size_t>(std::max(0, loader.batches_per_epoch));
    rng_.seed(settings.seed);
    balancing_ = false;
    ChooseRows(settings);
    // One batch again and again: each of its rows comes once.
    weight_column_ = one_batch_ ? std::string() : loader.weight_column;
    if (!weight_column_.empty()) SumWeights();
    balance_rng_.seed(settings.balance_seed);
    if (settings.Balances()) SetClassBalancing(settings.balance_mode, settings.balance_target, settings.balance_seed);
    Reset();
    if (settings.Balances() || loader.ChangesBatches())
        spdlog::info("ParquetArrowBatcher: the Data Loader reads {} of {} {} rows in {} row groups, {} batches an epoch",
                     num_samples_, part_rows_, BatcherPhaseName(split_phase_), read_groups_.size(), GetNumBatches());
}

// Rows to use: the rows RowOrder keeps of the same table in memory. It is
// given every row's number and class for as long as it chooses; one bit a row
// stays.
void ParquetArrowBatcher::ChooseRows(const RowOrderSettings& settings) {
    used_ = {};
    kept_.clear();
    keeps_rows_ = false;
    read_groups_ = assigned_row_groups_;
    num_samples_ = part_rows_;
    if (settings.loader.rows == LoaderSettings::Rows::All || part_rows_ == 0) return;

    const auto file_rows = static_cast<size_t>(dataset_->GetNumRows());
    const bool by_class = label_col_idx_ >= 0 && !(role_transform_ && role_transform_->form == TargetForm::Float &&
                                                   role_transform_->target_width > 0);
    // A row of weight 0 is not in the one batch either.
    const bool weighed = one_batch_ && !settings.loader.weight_column.empty();
    if (weighed) CheckWeightColumn(*dataset_->GetSchema(), settings.loader.weight_column);
    const uint64_t needed = part_rows_ * (sizeof(size_t) + sizeof(uint32_t)) +
                            file_rows * ((by_class ? sizeof(int) : 0) + (weighed ? sizeof(float) : 0));
    CheckChoiceMemory(part_rows_, needed);
    std::vector<size_t> rows;
    rows.reserve(part_rows_);
    std::vector<int> classes(by_class ? file_rows : 0, -1);
    std::vector<float> weights(weighed ? file_rows : 0, 0.0f);
    std::vector<double> numbers;
    NumberedClasses numbered(label_column_);
    std::vector<int64_t> asked;
    std::vector<int32_t> found;
    std::string problem;
    for (const int g : assigned_row_groups_) {
        const auto first = static_cast<size_t>(dataset_->GetRowGroupFirstRow(g));
        const auto partition = partition_column_.empty() ? nullptr : dataset_->ReadRowGroupColumn(g, partition_column_);
        const auto own = PartRowsOfGroup(g, dataset_->GetRowGroupSize(g), partition.get(), problem);
        for (const size_t row : own) rows.push_back(first + row);
        asked.assign(own.begin(), own.end());
        if (const auto column = weighed ? dataset_->ReadRowGroupColumn(g, settings.loader.weight_column) : nullptr) {
            numbers.clear();
            ColumnNumbersAt(*column, 0, asked, numbers);
            for (size_t i = 0; i < own.size(); ++i) weights[first + own[i]] = static_cast<float>(numbers[i]);
        }
        const auto labels = !classes.empty() && !own.empty() ? dataset_->ReadRowGroupColumn(g, label_column_) : nullptr;
        if (!labels) continue;
        if (label_policy_) {
            found.assign(own.size(), -1);
            ClassesOfRows(*label_policy_, *labels, asked.data(), asked.size(), found.data(), BatcherPhaseName(split_phase_));
            for (size_t i = 0; i < own.size(); ++i) classes[first + own[i]] = found[i];
        } else if (const auto read = numbered.Read(*labels, own, std::span(classes).subspan(first)); !read.ok()) {
            spdlog::warn("ParquetArrowBatcher: the classes of the rows could not be read ({})", read.ToString());
            classes.clear();
        }
    }
    if (!label_policy_) numbered.Finish(classes);

    const std::vector<uint32_t> used = ChooseUsedRows(settings, rows, {classes, {}, weights});
    used_.assign(file_rows, false);
    for (const uint32_t row : used) used_[row] = true;
    num_samples_ = used.size();
    std::erase_if(read_groups_, [&](int g) {
        const auto first = static_cast<size_t>(dataset_->GetRowGroupFirstRow(g));
        const auto at = std::lower_bound(used.begin(), used.end(), first);
        return at == used.end() || *at >= first + static_cast<size_t>(dataset_->GetRowGroupSize(g));
    });
    const double part_of_file = static_cast<double>(num_samples_) / static_cast<double>(file_rows);
    keeps_rows_ = part_of_file * static_cast<double>(dataset_->GetInMemoryBytesEstimate()) <=
                  static_cast<double>(DataBudgetBytes() / 4);
}

// One pass over the Weight column, a row group at a time.
void ParquetArrowBatcher::SumWeights() {
    CheckWeightColumn(*dataset_->GetSchema(), weight_column_);
    weight_sum_ = 0.0;
    weighed_rows_ = 0;
    std::vector<int64_t> rows;
    std::vector<double> weights;
    std::string problem;
    for (const int g : read_groups_) {
        const auto partition = partition_column_.empty() ? nullptr : dataset_->ReadRowGroupColumn(g, partition_column_);
        const auto used = UsedRowsOfGroup(g, dataset_->GetRowGroupSize(g), partition.get(), problem);
        const auto column = dataset_->ReadRowGroupColumn(g, weight_column_);
        if (!column) throw std::runtime_error("the Weight column '" + weight_column_ + "' could not be read from '" +
                                              dataset_->GetFilePath() + "'");
        rows.assign(used.begin(), used.end());
        weights.clear();
        ColumnNumbersAt(*column, 0, rows, weights);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto weight = static_cast<float>(weights[i]);  // as in memory
            CheckWeight(weight, weight_column_, static_cast<uint64_t>(dataset_->GetRowGroupFirstRow(g) + rows[i]));
            weight_sum_ += weight;
            weighed_rows_ += weight > 0.0f;
        }
    }
    if (num_samples_ > 0 && weighed_rows_ == 0) ThrowNoWeight(weight_column_);
}

// The round keeps its length: its draws, each from all the rows used, dealt
// to a row as it is read by its share of the weight not yet read.
void ParquetArrowBatcher::WeighGroupRows(ResidentGroup& group) {
    const std::vector<int64_t> rows(group.rows.begin(), group.rows.end());
    std::vector<double> weights;
    ColumnNumbersAt(*group.table->GetColumnByName(weight_column_), 0, rows, weights);
    std::vector<size_t> drawn;
    drawn.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const double weight = static_cast<float>(weights[i]);
        if (!(weight > 0.0)) continue;
        // The sum left is rounded: it may fall below this weight before the last row.
        const double share = weight_left_ > weight ? weight / weight_left_ : 1.0;
        const uint64_t mine = --weighed_rows_left_ == 0 ? draws_left_ : portable::Binomial(balance_rng_, draws_left_, share);
        weight_left_ -= weight;
        draws_left_ -= mine;
        drawn.insert(drawn.end(), static_cast<size_t>(mine), group.rows[i]);
    }
    group.rows = std::move(drawn);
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
    const size_t target = BalanceTargetCount(std::move(counts), balance_target_);
    if (balance_mode_ == "oversample")
        OversampledRowCount(present, target, std::numeric_limits<size_t>::max());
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
            entry.extra_left = std::min<uint64_t>(target, entry.rows);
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

    // Marked groups use their partition column, irrespective of ratios.
    if (!partition_column_.empty()) {
        assigned_row_groups_.reserve(total_groups);
        for (int i = 0; i < total_groups; ++i) assigned_row_groups_.push_back(i);
        return;
    }
    const auto [train_end, val_end] = FileOrderSplitEnds(total_groups, train_split_, val_split_);
    int train_cutoff = static_cast<int>(train_end);
    const int val_cutoff = static_cast<int>(val_end);

    // The two-way split reserves at least one group per side when possible.
    if (val_split_ <= 0.f && train_split_ < 1.f) {
        if (total_groups >= 2)
            train_cutoff = std::clamp(train_cutoff, 1, total_groups - 1);
        else
            train_cutoff = total_groups;
    }

    assigned_row_groups_.reserve(total_groups);
    if (effective_phase == BatcherPhase::Train) {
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
    epoch_group_order_ = read_groups_;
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
        // This split's rows of the group, then in a seeded order when shuffling.
        ResidentGroup group = ReadKeptGroup(group_idx);
        if (balancing_) BalanceGroupRows(group);
        else if (!weight_column_.empty()) WeighGroupRows(group);
        if (group.rows.empty()) continue;
        if (shuffle_) cyxwiz::portable::Shuffle(group.rows.begin(), group.rows.end(), rng_);
        window_rows_left_ += group.rows.size();
        window_.push_back(std::move(group));
        return true;
    }
    return false;
}

// A row group and the rows of it that are served; with keeps_rows_ those rows
// alone, read from the file once.
ParquetArrowBatcher::ResidentGroup ParquetArrowBatcher::ReadKeptGroup(int group_idx) {
    ResidentGroup group;
    if (const auto kept = kept_.find(group_idx); kept != kept_.end()) {
        group.table = kept->second.table;
        group.file_rows = kept->second.file_rows;
        group.rows.resize(group.file_rows->size());
        std::iota(group.rows.begin(), group.rows.end(), size_t{0});
        return group;
    }
    group.table = dataset_->ReadRowGroup(group_idx);
    if (!group.table) {
        // Its rows would vanish from every epoch (TOFIX223 0.3b, TAB-18).
        throw std::runtime_error("ParquetArrowBatcher: row group " + std::to_string(group_idx) + " of '" +
                                 dataset_->GetFilePath() + "' could not be read");
    }
    group.first_row = dataset_->GetRowGroupFirstRow(group_idx);
    std::string problem;
    const auto partition = partition_column_.empty() ? nullptr : group.table->GetColumnByName(partition_column_);
    group.rows = UsedRowsOfGroup(group_idx, group.table->num_rows(), partition.get(), problem);
    if (!problem.empty()) spdlog::warn("ParquetArrowBatcher: {} in row group {}", problem, group_idx);
    if (!keeps_rows_) return group;

    arrow::Int64Builder local;
    std::vector<int64_t> file_rows;
    file_rows.reserve(group.rows.size());
    for (const size_t row : group.rows) file_rows.push_back(group.first_row + static_cast<int64_t>(row));
    const std::vector<int64_t> rows(group.rows.begin(), group.rows.end());
    std::shared_ptr<arrow::Array> indices;
    auto status = local.AppendValues(rows);
    if (status.ok()) status = local.Finish(&indices);
    auto taken = status.ok() ? arrow::compute::Take(arrow::Datum(group.table), arrow::Datum(indices))
                             : arrow::Result<arrow::Datum>(status);
    if (!taken.ok())
        throw std::runtime_error("ParquetArrowBatcher: the rows used of row group " + std::to_string(group_idx) +
                                 " could not be kept: " + taken.status().ToString());
    kept_[group_idx] = {taken->table(), std::make_shared<const std::vector<int64_t>>(std::move(file_rows))};
    return ReadKeptGroup(group_idx);
}

void ParquetArrowBatcher::FillWindow() {
    while (window_.size() < window_groups_ && LoadNextRowGroup()) {
    }
}

size_t ParquetArrowBatcher::CountPartitionRowsInGroup(int row_group_idx) const {
    const auto partition = dataset_->ReadRowGroupColumn(row_group_idx, partition_column_);
    if (!partition && dataset_->GetSchema()->GetFieldIndex(partition_column_) >= 0) {
        throw std::runtime_error("ParquetArrowBatcher: row group " + std::to_string(row_group_idx) + " of '" +
                                 dataset_->GetFilePath() + "' could not be read");
    }
    std::string problem;
    return PartRowsOfGroup(row_group_idx, dataset_->GetRowGroupSize(row_group_idx), partition.get(), problem).size();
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
    batches_served_ = rows_before_ = 0;
    const size_t groups = read_groups_.size();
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

    StartRound();
}

// The next round of the rows; its first batch loads the window, so an order
// begun and not read (a batcher being set up) costs no read of the file.
void ParquetArrowBatcher::StartRound() {
    ShuffleEpochGroupOrder();
    if (balancing_) StartBalancedEpoch();
    weight_left_ = weight_sum_;
    weighed_rows_left_ = weighed_rows_;
    draws_left_ = num_samples_;
    current_group_position_ = 0;
    window_.clear();
    window_rows_left_ = 0;
    samples_served_ = 0;
}

// A file sorted by class mixes only as far as the window reaches: with more
// groups than the window, groups that hold one class each are said once.
void ParquetArrowBatcher::WarnSingleClassGroups() const {
    if (label_col_idx_ < 0 || window_groups_ >= read_groups_.size()) return;
    size_t single = 0;
    for (const int g : read_groups_)
        if (dataset_->RowGroupHoldsOneValue(g, label_column_)) ++single;
    if (single * 2 < read_groups_.size()) return;
    spdlog::warn("ParquetArrowBatcher: the label column '{}' holds one class in {} of {} row groups (the file "
                 "looks sorted by class); batches mix {} row groups at a time, so a class can fill many batches "
                 "in a row. Shuffle the rows before saving the file, or raise the data budget.",
                 label_column_, single, read_groups_.size(), window_groups_);
}

// -----------------------------------------------------------------------------
// IsEpochComplete
// -----------------------------------------------------------------------------

bool ParquetArrowBatcher::IsEpochComplete() const {
    return batches_per_epoch_ > 0 ? batches_served_ >= GetNumBatches() : RoundComplete();
}

bool ParquetArrowBatcher::RoundComplete() const {
    if (!batch_size_) return true;
    const size_t effective_samples = drop_last_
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
    const size_t round = RoundBatches();
    return round > 0 && batches_per_epoch_ > 0 ? batches_per_epoch_ : round;
}

size_t ParquetArrowBatcher::RoundBatches() const {
    if (batch_size_ == 0 || num_samples_ == 0) return 0;
    if (drop_last_) return num_samples_ / batch_size_;
    return 1 + (num_samples_ - 1) / batch_size_;
}

// -----------------------------------------------------------------------------
// Preprocessing setters (same semantics as ArrowDatasetBatcher)
// -----------------------------------------------------------------------------

void ParquetArrowBatcher::SetRoleTransform(const RoleTransform& transform) {
    if (transform.labels && transform.labels != label_policy_)
        throw std::logic_error("ParquetArrowBatcher: the role transform's label policy is not the run's policy "
                               "this batcher was made with");
    if (transform.form == TargetForm::OneHot && transform.classes == 0)
        throw std::invalid_argument("ParquetArrowBatcher: one-hot targets need the number of classes");
    const size_t width = transform.form == TargetForm::Float ? std::max<size_t>(1, transform.target_width) : 1;
    ValidateTableTargetScales("ParquetArrowBatcher", width, transform.target_offsets, transform.target_scales);

    // Replacing a role must also remove its old exclusions, secondary
    // targets and normalization. Restore the previous selection on refusal.
    RoleTransform next = transform;
    auto offsets = next.target_offsets;
    auto scales = next.target_scales;
    TableNormalize normalization;
    TokenRowLengths lengths;
    auto previous_excluded = std::move(excluded_columns_);
    auto previous_labels = std::move(label_col_indices_);
    auto previous_features = std::move(feature_cols_);
    try {
        excluded_columns_.clear();
        label_col_indices_.clear();
        if (transform.form == TargetForm::Float && transform.target_width > 0) {
            SetTargetColumns(transform.target_width, transform.event_column);
        } else {
            if (label_col_idx_ >= 0) label_col_indices_.push_back(label_col_idx_);
            SelectFeatureColumns();
        }
        ExcludeColumns(transform.excluded_columns);
        const auto names = FeatureColumnNames();
        lengths.Configure(transform.token_padding, names, kUploader, BatcherPhaseName(split_phase_));
        if (transform.normalize) {
            if (transform.per_column && !transform.norm_columns.empty() &&
                transform.norm_columns.size() != num_features_)
                throw std::invalid_argument("ParquetArrowBatcher: Normalize needs one name per feature column");
            normalization.Set(transform.norm_mean, transform.norm_std, transform.per_column, transform.channel_mean,
                              transform.channel_std, num_features_, transform.norm_columns, names);
        }
    } catch (...) {
        excluded_columns_ = std::move(previous_excluded);
        label_col_indices_ = std::move(previous_labels);
        feature_cols_ = std::move(previous_features);
        num_features_ = feature_cols_.size();
        throw;
    }
    if (previous_features != feature_cols_ || previous_labels != label_col_indices_) missing_values_checked_ = false;
    target_form_ = transform.form;
    num_classes_ = transform.classes;
    target_offsets_ = std::move(offsets);
    target_scales_ = std::move(scales);
    normalize_ = std::move(normalization);
    token_lengths_ = std::move(lengths);
    role_transform_ = std::move(next);
}

std::vector<std::string> ParquetArrowBatcher::ClassNames() const {
    // A continuous target's columns hold values, not classes.
    if (!target_form_ || (*target_form_ == TargetForm::Float && !label_col_indices_.empty())) return {};
    if (label_policy_ && !label_policy_->classes.empty()) return label_policy_->AllClassNames();
    // Class numbers from a Text Tokenizer carry their names.
    const auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    const auto field = schema && !label_column_.empty() ? schema->GetFieldByName(label_column_) : nullptr;
    return field ? ClassNamesOfField(*field) : std::vector<std::string>{};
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
// counts come from the file's row-group statistics, so no data is read.
// FillRows checks missing statistics and NaNs before publishing a batch.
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
            spdlog::debug("ParquetArrowBatcher: no null count for column '{}'; checking loaded row groups", name);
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

Batch ParquetArrowBatcher::GetNextBatch() { return ReadBatch(false); }

void ParquetArrowBatcher::SkipBatches(size_t batches) {
    // Preserve the identical RNG draws, group changes and validation. Token
    // lengths also track per-row statistics, so use their ordinary path.
    if (token_lengths_.Active()) return IBatcher::SkipBatches(batches);
    for (size_t i = 0; i < batches && !IsEpochComplete(); ++i)
        if (!ReadBatch(true).size) break;
}

Batch ParquetArrowBatcher::ReadBatch(bool skip) {
    Batch batch;
    batch.size = 0;

    if (IsEpochComplete()) {
        return batch;
    }
    RefuseMissingValues();
    if (RoundComplete()) {
        rows_before_ += samples_served_;
        StartRound();
    }
    FillWindow();

    // Each row of the batch is drawn at random from all the rows left in the
    // window (without shuffle: the one resident group, in order). A group the
    // draw drains leaves the window for the next one of the epoch's order; the
    // batch keeps its table until its rows are read.
    struct Source {
        std::shared_ptr<arrow::Table> table;
        std::vector<int64_t> rows;  // local rows, in the order drawn
        std::vector<size_t> slots;  // each one's place in the batch
    };
    std::vector<Source> sources;
    size_t drawn = 0;
    while (drawn < batch_size_ && window_rows_left_ > 0) {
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
        for (size_t view = 0; view < views_; ++view) {
            source->rows.push_back(static_cast<int64_t>(local));
            if (skip) continue;
            source->slots.push_back(drawn * views_ + view);
            batch.row_ids.push_back(group.FileRow(local));
        }
        ++drawn;
        if (group.Left() == 0) {
            window_.erase(window_.begin() + static_cast<std::ptrdiff_t>(g));
            LoadNextRowGroup();
        }
    }

    // If we filled zero rows, the epoch is over and there's no partial batch
    // to return.
    if (drawn == 0) {
        batches_served_ = batches_per_epoch_;
        return batch;
    }
    const size_t rows_filled = drawn * views_;
    const size_t place = rows_before_ + samples_served_;
    samples_served_ += drawn;
    ++batches_served_;

    // The rows are read a group at a time (one typed pass per column), then
    // put in the order they were drawn.
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    std::vector<float> batch_data(TableFloatElements(rows_filled, num_features_), 0.0f);
    std::vector<int> batch_labels(target_form_ == TargetForm::Float ? 0 : rows_filled, 0);
    std::vector<float> batch_labels_float(
        target_form_ == TargetForm::Float ? TableFloatElements(rows_filled, regression_target_width) : 0, 0.0f);
    std::vector<size_t> slot_of;  // read position -> place in the batch
    if (!skip && sources.size() > 1) slot_of.reserve(rows_filled);
    size_t offset = 0;
    for (const Source& source : sources) {
        FillRows(*source.table, source.rows.data(), source.rows.size(), offset, batch_data, batch_labels,
                 batch_labels_float, skip ? nullptr : &batch.loader);
        offset += source.rows.size();
        if (!skip && sources.size() > 1) slot_of.insert(slot_of.end(), source.slots.begin(), source.slots.end());
    }
    if (skip) {
        // FillRows still checks nulls, NaNs, numerical types and class IDs.
        // Width validation normally happens while materializing one-hot labels.
        if (target_form_ == TargetForm::OneHot && label_col_idx_ >= 0)
            for (const auto label : batch_labels) CheckClassLabelInWidth("ParquetArrowBatcher", label, num_classes_);
        TakeTrace(rows_filled);
        batch.size = rows_filled;
        return batch;
    }
    // Keep labels attached as each swap puts one row in its final slot.
    // The permutation itself records progress. No second feature matrix.
    for (size_t i = 0; i < slot_of.size(); ++i) {
        while (slot_of[i] != i) {
            const size_t j = slot_of[i];
            const auto swap_rows = [i, j](std::vector<float>& values, size_t width) {
                auto first = values.begin() + static_cast<std::ptrdiff_t>(i * width);
                std::swap_ranges(first, first + static_cast<std::ptrdiff_t>(width),
                                 values.begin() + static_cast<std::ptrdiff_t>(j * width));
            };
            swap_rows(batch_data, num_features_);
            if (target_form_ == TargetForm::Float) swap_rows(batch_labels_float, regression_target_width);
            else std::swap(batch_labels[i], batch_labels[j]);
            std::swap(slot_of[i], slot_of[j]);
        }
    }

    // Count before Normalize and before the runtime clamp on all-padding rows.
    std::vector<int32_t> counts;
    if (token_lengths_.Active())
        counts=token_lengths_.Count(batch_data.data(),rows_filled,num_features_,batch.row_ids.data(),false);
    if (TakeTrace(rows_filled)) try {
        auto trace=std::make_shared<backward_history::BatchReceipt>();
        trace->rows=batch.row_ids;
        trace->origin={backward_history::ReaderKind::Parquet,place};
        trace->Add("Read row group","File row","Batch slot",[&](size_t i) {
            const auto row=batch.row_ids[i];
            const int group=dataset_->RowGroupForRow(row);
            if (group<0) return std::string("Row group unavailable");
            return "Group "+std::to_string(group)+"   Offset "+
                   std::to_string(row-dataset_->GetRowGroupFirstRow(group))+
                   "   File row "+std::to_string(row);
        });
        trace->Table(num_features_,"Streamed Parquet",normalize_.active,!target_scales_.empty());
        if (!counts.empty()) trace->Tokens(counts,num_features_);
        batch.trace=std::move(trace);
    } catch (...) {}
    if (!counts.empty()) {
        for (auto& n:counts) if (!n) n=1;
        batch.lengths=token_lengths_.Upload(counts);
    }
    FinishBatch(batch, rows_filled, batch_data, batch_labels, batch_labels_float);
    batch.last = IsEpochComplete();
    if (batch.last) token_lengths_.EndPass();
    return batch;
}

// Rows `rows` (n of them) of a loaded row group into the batch buffers
// from row `dst`: the feature columns, the label, the regression targets.
void ParquetArrowBatcher::FillRows(const arrow::Table& table, const int64_t* rows, size_t n, size_t dst,
                                   std::vector<float>& batch_data, std::vector<int>& batch_labels,
                                   std::vector<float>& batch_labels_float, LoaderSample* sample) const {
    const auto start = std::chrono::steady_clock::now();
    int helpers = 0;
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    const int num_cols_in_table = table.num_columns();
    const int64_t num_rows = table.num_rows();
    // Some Parquet files omit null statistics. Check the loaded columns
    // before any worker can read the unspecified storage of a null cell.
    std::vector<MissingColumn> nan_columns;
    const auto check_nulls = [&](int index, bool target) {
        if (index < 0 || index >= num_cols_in_table) return;
        const auto& column = *table.columns()[static_cast<size_t>(index)];
        if (column.null_count() == 0) return;
        auto missing = CountMissingColumn(table.schema()->field(index)->name(), column, target);
        missing.at_least = true;
        nan_columns.push_back(std::move(missing));
    };
    for (int index : feature_cols_) check_nulls(index, false);
    for (int index : label_col_indices_) check_nulls(index, true);
    if (!nan_columns.empty())
        ThrowIfMissingValues("ParquetArrowBatcher", nan_columns, dataset_ ? dataset_->GetNumRows() : -1);
    // Every column goes through the one typed reader, for any chunking (TOFIX223
    // 0.3b, TAB-18: a chunked column, a uint64 column or an unread type was
    // left 0). Types are checked here, before the workers: a throw inside one
    // ends the process.
    RequireNumberColumns("ParquetArrowBatcher", table, feature_cols_, "feature");

    // Visit each selected source value once, including chunk lookup. Test
    // floating values before conversion, when overflow and underflow are visible.
    const auto gather = [&](size_t begin, size_t end, std::vector<MissingColumn>& missing) {
        for (size_t feature = begin; feature < end; ++feature) {
            const int col = feature_cols_[feature];
            if (col < 0 || col >= num_cols_in_table) continue;
            const auto& name = table.schema()->field(col)->name();
            float* dest = batch_data.data() + dst * num_features_ + feature;
            int64_t nans = 0;
            VisitNumberColumn(*table.column(col), rows, n, num_rows, [&](size_t row, auto value) {
                if constexpr (std::is_floating_point_v<decltype(value)>) {
                    if (MissingNumericCell(value, &name)) ++nans;
                }
                dest[row * num_features_] = static_cast<float>(value);
            });
            if (nans) missing.push_back({name, nans, false, true, nans, false});
        }
    };

    if (num_workers_ > 1 && feature_cols_.size() > 1) {
        const size_t worker_count = std::min(static_cast<size_t>(num_workers_), feature_cols_.size());
        const size_t chunk_size = 1 + (feature_cols_.size() - 1) / worker_count;
        // A worker cannot throw across a thread boundary. Collect failures
        // in column order, and keep results alive until every worker joins.
        struct Result {
            std::vector<MissingColumn> missing;
            std::exception_ptr error;
        };
        std::vector<Result> results(worker_count);
        std::vector<std::jthread> workers;
        workers.reserve(worker_count);
        for (size_t worker = 0; worker < worker_count; ++worker) {
            const size_t begin = worker * chunk_size;
            if (begin >= feature_cols_.size()) break;
            const size_t end = std::min(feature_cols_.size(), begin + chunk_size);
            workers.emplace_back([&, worker, begin, end] {
                try {
                    gather(begin, end, results[worker].missing);
                } catch (...) {
                    results[worker].error = std::current_exception();
                }
            });
        }
        helpers = static_cast<int>(workers.size());
        for (auto& worker : workers) worker.join();
        for (auto& result : results) {
            if (result.error) std::rethrow_exception(result.error);
            for (auto& column : result.missing) nan_columns.push_back(std::move(column));
        }
    } else {
        gather(0, feature_cols_.size(), nan_columns);
    }
    if (sample) {
        sample->parquet = true;
        sample->columns = static_cast<int>(feature_cols_.size());
        sample->allowed = num_workers_;
        sample->helpers = std::max(sample->helpers, helpers);
        sample->conversion_ms = std::max(0.f, sample->conversion_ms) + std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }

    const auto refuse_nan = [&] {
        ThrowIfMissingValues("ParquetArrowBatcher", nan_columns, dataset_ ? dataset_->GetNumRows() : -1);
    };

    // The label of the same rows, then any further regression targets.
    if (label_col_idx_ < 0 || label_col_idx_ >= num_cols_in_table) {
        refuse_nan();
        return;
    }
    // A label is read in the run's target form; without one it is not read
    // (no form is guessed).
    if (!target_form_)
        throw std::runtime_error("ParquetArrowBatcher: the label column '" + label_column_ +
                                 "' has no target form: the run's role transform was not set before the first batch");
    const bool float_targets = target_form_ == TargetForm::Float;
    const auto& label = *table.column(label_col_idx_);
    const auto gather_target = [&](int column_index, size_t t) {
        const auto& name = table.schema()->field(column_index)->name();
        float* const first = batch_labels_float.data() + dst * regression_target_width + t;
        const auto nans = GatherTargetColumn("ParquetArrowBatcher", name, *table.column(column_index),
                                             rows, n, num_rows, first, regression_target_width,
                                             target_offsets_, target_scales_, t);
        if (nans > 0) nan_columns.push_back({name, nans, true, true, nans, false});
    };
    if (label_policy_) {
        // Each label cell's class through the run's label policy (a text, or
        // a number it renumbers). Empty cells, NaN and empty texts are
        // missing labels, refused below.
        std::vector<int32_t> classes(float_targets ? n : 0);
        const int64_t missing_labels = ClassesOfRows(*label_policy_, label, rows, n,
                                                     float_targets ? classes.data() : batch_labels.data() + dst,
                                                     BatcherPhaseName(split_phase_));
        if (float_targets) {
            // A scalar target (BCE) reads the policy's class as a float.
            for (size_t b = 0; b < n; ++b)
                batch_labels_float[(dst + b) * regression_target_width] =
                    target_scales_.empty() ? static_cast<float>(classes[b])
                                           : TableTargetValue("ParquetArrowBatcher", label_column_, classes[b],
                                                              target_offsets_[0], target_scales_[0]);
        }
        if (missing_labels > 0)
            nan_columns.push_back({table.schema()->field(label_col_idx_)->name(), missing_labels, true, true, 0,
                                   IsTextLabelType(*label.type())});
    } else {
        RequireNumberColumns("ParquetArrowBatcher", table, {label_col_idx_}, "label", /*allow_bool=*/true);
        if (float_targets) {
            gather_target(label_col_idx_, 0);
        } else {
            const auto nans = GatherClassColumn("ParquetArrowBatcher", label_column_, label, rows, n,
                                                num_rows, batch_labels.data() + dst);
            if (nans > 0)
                nan_columns.push_back({label_column_, nans, true, true, nans, false});
        }
        refuse_nan();
    }

    if (float_targets && label_col_indices_.size() > 1) {
        const std::vector<int> targets(label_col_indices_.begin() + 1, label_col_indices_.end());
        RequireNumberColumns("ParquetArrowBatcher", table, targets, "target");
        for (size_t target = 1; target < label_col_indices_.size(); ++target) {
            const int column_index = label_col_indices_[target];
            if (column_index < 0 || column_index >= num_cols_in_table) continue;
            gather_target(column_index, target);
        }
    }
    refuse_nan();
}

// The filled rows as the batch: Normalize, the feature tensor and the label
// form.
void ParquetArrowBatcher::FinishBatch(Batch& batch, size_t rows_filled, std::vector<float>& batch_data,
                                      const std::vector<int>& batch_labels,
                                      std::vector<float>& batch_labels_float) const {
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    // Normalize in place (one pair, or one per feature column)
    normalize_.Apply(batch_data.data(), rows_filled * num_features_, num_features_);

    // Materialize the feature tensor
    std::vector<size_t> data_shape = {rows_filled, num_features_};
    batch.data = HostBatchTensor(kUploader, "features", data_shape, batch_data.data());

    // Materialize float, one-hot, or class-index labels.
    if (target_form_ == TargetForm::Float && label_col_idx_ >= 0) {
        batch.labels = HostBatchTensor(kUploader, "labels", {rows_filled, regression_target_width},
                                       batch_labels_float.data());
    } else if (target_form_ == TargetForm::ClassIndex && label_col_idx_ >= 0) {
        std::vector<size_t> label_shape = {rows_filled};
        batch.labels = HostBatchTensor(kUploader, "labels", label_shape, batch_labels.data(), DataType::Int32);
    } else if (target_form_ == TargetForm::OneHot && label_col_idx_ >= 0) {
        OneHotElements("ParquetArrowBatcher", rows_filled, num_classes_);
        batch.labels = Tensor({rows_filled, num_classes_}, DataType::Float32);
        float* const values = batch.labels.MutableData<float>();
        for (size_t i = 0; i < rows_filled; ++i) {
            const int lbl = batch_labels[i];
            CheckClassLabelInWidth("ParquetArrowBatcher", lbl, num_classes_);
            values[i * num_classes_ + static_cast<size_t>(lbl)] = 1.0f;
        }
        RecordBatchUpload(kUploader, "labels", BatchUploadReason::Batch, batch.labels.Shape(), DataType::Float32);
    }

    batch.size = rows_filled;
}

size_t ParquetArrowBatcher::SourceSampleCount() const {
    return dataset_ ? static_cast<size_t>(dataset_->GetNumRows()) : 0;
}

namespace {

// A column's values at `rows` (source row numbers) read a row group at a
// time: only the groups that hold a wanted row are read, and each is given
// only its own rows (linear in the rows). `read` takes the group's column,
// its first row, the group's rows and their slots in `rows`.
template <typename Read>
bool ReadRowsByGroup(const ParquetBackedDataset& dataset, const std::string& column, const std::vector<int64_t>& rows,
                     std::string& error, Read read) {
    const int64_t total = dataset.GetNumRows();
    for (const int64_t row : rows) {
        if (row < 0 || row >= total) {
            error = "row " + std::to_string(row) + " is outside the file";
            return false;
        }
    }
    std::vector<size_t> order(rows.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });
    size_t next = 0;
    std::vector<int64_t> group_rows;
    std::vector<size_t> slots;
    while (next < order.size()) {
        const int group = dataset.RowGroupForRow(rows[order[next]]);
        const int64_t first = dataset.GetRowGroupFirstRow(group);
        const int64_t end = first + dataset.GetRowGroupSize(group);
        group_rows.clear();
        slots.clear();
        for (; next < order.size() && rows[order[next]] < end; ++next) {
            group_rows.push_back(rows[order[next]]);
            slots.push_back(order[next]);
        }
        const auto chunked = dataset.ReadRowGroupColumn(group, column);
        if (!chunked) {
            error = "the file has no column '" + column + "'";
            return false;
        }
        read(*chunked, first, group_rows, slots);
    }
    return true;
}

}  // namespace

bool ParquetArrowBatcher::ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows,
                                           std::vector<std::string>& values, std::string& error) const {
    if (!dataset_) {
        error = "the file is not open";
        return false;
    }
    values.assign(rows.size(), std::string());
    std::vector<std::string> group_values;
    return ReadRowsByGroup(*dataset_, column, rows, error,
                           [&](const arrow::ChunkedArray& chunked, int64_t first, const std::vector<int64_t>& group_rows,
                               const std::vector<size_t>& slots) {
                               group_values.clear();
                               ColumnTextAt(chunked, first, group_rows, group_values);
                               for (size_t k = 0; k < slots.size(); ++k) values[slots[k]] = std::move(group_values[k]);
                           });
}

bool ParquetArrowBatcher::ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows,
                                              std::vector<double>& values, std::string& error) const {
    if (!dataset_) {
        error = "the file is not open";
        return false;
    }
    values.assign(rows.size(), std::nan(""));
    std::vector<double> group_values;
    return ReadRowsByGroup(*dataset_, column, rows, error,
                           [&](const arrow::ChunkedArray& chunked, int64_t first, const std::vector<int64_t>& group_rows,
                               const std::vector<size_t>& slots) {
                               group_values.clear();
                               ColumnNumbersAt(chunked, first, group_rows, group_values);
                               for (size_t k = 0; k < slots.size(); ++k) values[slots[k]] = group_values[k];
                           });
}

std::vector<size_t> ParquetArrowBatcher::PartRowsOfGroup(int group, int64_t rows_in_group,
                                                         const arrow::ChunkedArray* partition,
                                                         std::string& problem) const {
    std::vector<size_t> rows;
    if (!partition_column_.empty()) {
        if (!partition || partition->num_chunks() == 0) {
            problem = "the partition column '" + partition_column_ + "' is not there";
            return rows;
        }
        int64_t offset = 0;
        for (const auto& chunk : partition->chunks()) {
            if (chunk->type_id() != arrow::Type::INT8) {
                problem = "the partition column '" + partition_column_ + "' holds " + chunk->type()->ToString() +
                          " (expected int8)";
                rows.clear();
                return rows;
            }
            const int8_t* data = std::static_pointer_cast<arrow::Int8Array>(chunk)->raw_values();
            for (int64_t i = 0; i < chunk->length(); ++i)
                if (static_cast<int>(data[i]) == partition_value_) rows.push_back(static_cast<size_t>(offset + i));
            offset += chunk->length();
        }
    } else if (row_split_) {
        const uint8_t phase = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
        const auto offset = static_cast<size_t>(row_split_->group_offset[static_cast<size_t>(group)]);
        for (int64_t i = 0; i < rows_in_group; ++i)
            if (row_split_->bucket[offset + static_cast<size_t>(i)] == phase) rows.push_back(static_cast<size_t>(i));
    } else {
        rows.resize(static_cast<size_t>(rows_in_group));
        std::iota(rows.begin(), rows.end(), size_t{0});
    }
    return rows;
}

std::vector<size_t> ParquetArrowBatcher::UsedRowsOfGroup(int group, int64_t rows_in_group,
                                                         const arrow::ChunkedArray* partition,
                                                         std::string& problem) const {
    std::vector<size_t> rows = PartRowsOfGroup(group, rows_in_group, partition, problem);
    if (!used_.empty()) {
        const auto first = static_cast<size_t>(dataset_->GetRowGroupFirstRow(group));
        std::erase_if(rows, [&](size_t row) { return !used_[first + row]; });
    }
    return rows;
}

bool ParquetArrowBatcher::VisitPartColumns(const std::vector<std::string>& columns, const PartColumnsVisitor& visit,
                                           std::string& error) const {
    if (!dataset_) {
        error = "the file is not open";
        return false;
    }
    // A row group at a time: its columns read, this part's rows of it
    // visited, then let go.
    std::vector<int> groups = assigned_row_groups_;
    std::sort(groups.begin(), groups.end());
    std::vector<std::shared_ptr<arrow::ChunkedArray>> read(columns.size());
    std::vector<int64_t> part;
    for (const int group : groups) {
        std::string problem;
        const auto partition =
            partition_column_.empty() ? nullptr : dataset_->ReadRowGroupColumn(group, partition_column_);
        const auto rows = PartRowsOfGroup(group, dataset_->GetRowGroupSize(group), partition.get(), problem);
        if (!problem.empty()) {
            error = problem;
            return false;
        }
        if (rows.empty()) continue;
        for (size_t c = 0; c < columns.size(); ++c) {
            read[c] = dataset_->ReadRowGroupColumn(group, columns[c]);
            if (!read[c]) {
                error = "the file has no column '" + columns[c] + "'";
                return false;
            }
        }
        part.assign(rows.begin(), rows.end());
        if (!visit(read, part, error)) return false;
    }
    return true;
}

std::optional<Batch> ParquetArrowBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (!dataset_ || indices.empty()) return std::nullopt;
    RefuseMissingValues();
    const size_t total = static_cast<size_t>(dataset_->GetNumRows());
    const size_t regression_target_width = std::max<size_t>(1, label_col_indices_.size());
    std::vector<float> batch_data(TableFloatElements(indices.size(), num_features_), 0.0f);
    std::vector<int> batch_labels(target_form_ == TargetForm::Float ? 0 : indices.size(), 0);
    std::vector<float> batch_labels_float(
        target_form_ == TargetForm::Float ? TableFloatElements(indices.size(), regression_target_width) : 0, 0.0f);
    Batch batch;
    batch.row_ids.reserve(indices.size());
    std::vector<int64_t> local;
    for (size_t i = 0; i < indices.size();) {
        const size_t index = indices[i];
        if (index >= total)
            throw std::out_of_range("row " + std::to_string(index) + " is outside the " + std::to_string(total) +
                                    " rows");
        const int group = dataset_->RowGroupForRow(static_cast<int64_t>(index));
        const auto first = static_cast<size_t>(dataset_->GetRowGroupFirstRow(group));
        const auto end = first + static_cast<size_t>(dataset_->GetRowGroupSize(group));
        const auto table = dataset_->ReadRowGroup(group);
        if (!table) throw std::runtime_error("row group " + std::to_string(group) + " could not be read");
        // Gather a consecutive run of requests in this group in one typed pass.
        const size_t dst = i;
        local.clear();
        do {
            local.push_back(static_cast<int64_t>(indices[i] - first));
            batch.row_ids.push_back(static_cast<int64_t>(indices[i]));
            ++i;
        } while (i < indices.size() && indices[i] >= first && indices[i] < end);
        FillRows(*table, local.data(), local.size(), dst, batch_data, batch_labels, batch_labels_float);
    }
    if (token_lengths_.Active())
        batch.lengths = token_lengths_.Upload(
            token_lengths_.Count(batch_data.data(), indices.size(), num_features_, batch.row_ids.data()));
    FinishBatch(batch, indices.size(), batch_data, batch_labels, batch_labels_float);
    return batch;
}

std::optional<BatcherPhase> ParquetArrowBatcher::SourceSamplePart(size_t index) const {
    // This batcher holds one part: the row is in it when its row group is
    // assigned here and, with a row split, its bucket is this part's.
    if (!dataset_ || index >= static_cast<size_t>(dataset_->GetNumRows())) return std::nullopt;
    const int group = dataset_->RowGroupForRow(static_cast<int64_t>(index));
    // Only epoch_group_order_ is shuffled. The assignment stays in file order.
    if (!std::binary_search(assigned_row_groups_.begin(), assigned_row_groups_.end(), group))
        return std::nullopt;
    if (!partition_column_.empty()) return std::nullopt;  // a partition column's value is not read here
    if (row_split_) {
        const uint8_t phase = split_phase_ == BatcherPhase::Val ? 1 : split_phase_ == BatcherPhase::Test ? 2 : 0;
        if (index >= row_split_->bucket.size() || row_split_->bucket[index] != phase) return std::nullopt;
    }
    return split_phase_;
}

std::optional<std::vector<size_t>> ParquetArrowBatcher::TrainSourceItems() const {
    // The Train part's rows of the row groups assigned here (a row split's
    // Train bucket, or the whole group). A time-series partition is not read
    // here: nullopt.
    if (!dataset_ || split_phase_ != BatcherPhase::Train || !partition_column_.empty()) return std::nullopt;
    std::vector<size_t> items;
    std::string problem;
    for (int group : assigned_row_groups_) {
        const auto first = static_cast<size_t>(dataset_->GetRowGroupFirstRow(group));
        for (const size_t row : PartRowsOfGroup(group, dataset_->GetRowGroupSize(group), nullptr, problem))
            items.push_back(first + row);
    }
    return items;
}


} // namespace cyxwiz
