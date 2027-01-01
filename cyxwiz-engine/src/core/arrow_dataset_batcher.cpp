#include "dataset_batcher.h"
#include "token_origin_buffer.h"
#include "sample_transform_history.h"
#include "sample_trace_presentation.h"
#include "sample_trace_partition.h"
#include "split_window_audit.h"
#include "batch_uploads.h"
#include "label_vocabulary.h"
#include "label_policy.h"
#include "label_column_resolver.h"
#include "feature_column_gather.h"
#include "split_partitioning.h"
#include "split_row_order.h"
#include "table_row_facts.h"
#include "class_label_range.h"
#include "file_order_split.h"
#include "missing_values.h"
#include "time_to_event_target.h"
#include "data_budget.h"
#include "device_data_budget.h"
#include "node_executors/text_column_utils.h"

#include <arrayfire.h>
#include <arrow/api.h>
#include <cyxwiz/device.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <charconv>
#include <limits>
#include <optional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

namespace cyxwiz {

namespace {

std::optional<int64_t> WindowIndex(const std::shared_ptr<arrow::ChunkedArray>& col, int64_t row) {
    if (!col || col->type()->id() != arrow::Type::INT64) return {};
    const auto s = col->GetScalar(row);
    if (!s.ok() || !(*s)->is_valid) return {};
    return static_cast<const arrow::Int64Scalar&>(**s).value;
}

void ReadWindowGeometry(const arrow::Table& table, sample_trace::WindowAudit& audit) {
    const auto metadata = table.schema()->metadata();
    if (!metadata) return;
    auto dimension = [&](const char* key) -> int64_t {
        const auto text = metadata->Get(key).ValueOr("");
        int64_t value = 0;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, value);
        return parsed.ec == std::errc{} && parsed.ptr == end && value > 0 ? value : 0;
    };
    const auto width = dimension("cyxwiz.input_width");
    const auto shift = dimension("cyxwiz.shift");
    if (width && shift) {
        audit.width = width;
        audit.shift = shift;
    }
}

constexpr size_t kBatchInspectionColumnPreviewLimit = 32;
// The copy budget's name for this batcher's uploads (batch_uploads.h).
constexpr const char* kUploader = "ArrowDatasetBatcher";

bool TryIsNullAt(const std::shared_ptr<arrow::ChunkedArray>& column,
                 int64_t global_row,
                 bool& is_null) {
    if (!column || global_row < 0 || global_row >= column->length()) {
        return false;
    }
    int64_t offset = 0;
    for (int chunk_index = 0; chunk_index < column->num_chunks(); ++chunk_index) {
        const auto& chunk = column->chunk(chunk_index);
        if (!chunk) {
            return false;
        }
        if (global_row < offset + chunk->length()) {
            is_null = chunk->IsNull(global_row - offset);
            return true;
        }
        offset += chunk->length();
    }
    return false;
}

void PopulateBatchInspection(
    Batch& batch,
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<int>& feature_columns,
    const std::vector<int>& label_columns,
    const std::vector<int64_t>& row_indices,
    size_t batch_start,
    size_t actual_batch_size) {
    auto& inspection = batch.inspection;
    inspection.available = table && table->schema();
    inspection.row_count = actual_batch_size;
    inspection.feature_column_count = feature_columns.size();
    inspection.label_column_count = label_columns.size();
    if (!inspection.available) {
        return;
    }

    const auto schema = table->schema();
    inspection.feature_columns_truncated =
        feature_columns.size() > kBatchInspectionColumnPreviewLimit;
    inspection.label_columns_truncated =
        label_columns.size() > kBatchInspectionColumnPreviewLimit;

    const auto append_preview = [&](const std::vector<int>& columns,
                                    std::vector<BatchColumnInspection>& preview) {
        const size_t count = std::min(
            columns.size(), kBatchInspectionColumnPreviewLimit);
        preview.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const int column_index = columns[i];
            if (column_index < 0 || column_index >= schema->num_fields()) {
                continue;
            }
            const auto& field = schema->field(column_index);
            preview.push_back({field->name(), field->type()->ToString()});
        }
    };
    append_preview(feature_columns, inspection.feature_columns_preview);
    append_preview(label_columns, inspection.label_columns_preview);

    inspection.null_summary_available = true;
    const auto count_nulls = [&](const std::vector<int>& columns,
                                 uint64_t& null_count) {
        for (int column_index : columns) {
            if (column_index < 0 || column_index >= table->num_columns()) {
                inspection.null_summary_available = false;
                return;
            }
            const auto& column = table->column(column_index);
            for (size_t row = 0; row < actual_batch_size; ++row) {
                const size_t position = batch_start + row;
                if (position >= row_indices.size()) {
                    inspection.null_summary_available = false;
                    return;
                }
                bool is_null = false;
                if (!TryIsNullAt(column, row_indices[position], is_null)) {
                    inspection.null_summary_available = false;
                    return;
                }
                ++inspection.inspected_value_count;
                if (is_null) {
                    ++null_count;
                }
            }
        }
    };
    count_nulls(feature_columns, inspection.feature_null_count);
    if (inspection.null_summary_available) {
        count_nulls(label_columns, inspection.label_null_count);
    }
}

}  // namespace

// ArrowDatasetBatcher Implementation

ArrowDatasetBatcher::ArrowDatasetBatcher(
    std::shared_ptr<ArrowDataset> dataset,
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
    bool balance_classes,
    const std::string& balance_mode,
    const std::string& balance_target,
    uint32_t balance_seed,
    std::shared_ptr<const LabelPolicy> label_policy)
    : dataset_(dataset)
    , label_column_(label_column)
    , label_policy_(std::move(label_policy))
    , num_workers_(std::max(0, num_workers))
    , partition_column_(partition_column)
    , partition_value_(partition_value)
    , split_phase_(split_phase)
{
    if (!dataset_) {
        spdlog::error("ArrowDatasetBatcher: Invalid dataset");
        return;
    }

    int64_t num_rows = dataset_->GetNumRows();

    // Phase 4 Time-Series: if a partition column was specified, walk the
    // column and collect row indices whose int8 partition value matches
    // partition_value_. Bypasses the train_split first-N% slicing so
    // each time-series batcher pulls from a disjoint, contiguous slice
    // of the windowed table that was assigned by TimeSeriesSplitOperator.
    bool partition_filtered = false;
    if (!partition_column_.empty()) {
        auto table = dataset_->GetArrowTable();
        if (table) {
            auto column = table->GetColumnByName(partition_column_);
            if (!column || column->num_chunks() == 0) {
                spdlog::warn("ArrowDatasetBatcher: partition_column '{}' not found in table - "
                             "falling back to train_split slicing",
                             partition_column_);
            } else {
                // Validate all chunks are int8 up front so we don't
                // collect a partial index set and then throw it away on
                // a mid-walk type mismatch.
                bool all_int8 = true;
                for (int c = 0; c < column->num_chunks(); ++c) {
                    if (column->chunk(c)->type_id() != arrow::Type::INT8) {
                        spdlog::warn("ArrowDatasetBatcher: partition_column '{}' chunk {} has type {} "
                                     "(expected int8) - falling back to train_split slicing",
                                     partition_column_, c,
                                     column->chunk(c)->type()->ToString());
                        all_int8 = false;
                        break;
                    }
                }
                if (all_int8) {
                    int64_t offset = 0;
                    for (int c = 0; c < column->num_chunks(); ++c) {
                        auto chunk = column->chunk(c);
                        const int64_t chunk_len = chunk->length();
                        auto arr = std::static_pointer_cast<arrow::Int8Array>(chunk);
                        const int8_t* data = arr->raw_values();
                        for (int64_t i = 0; i < chunk_len; ++i) {
                            if (static_cast<int>(data[i]) == partition_value_) {
                                part_rows_.push_back(static_cast<size_t>(offset + i));
                            }
                        }
                        offset += chunk_len;
                    }
                    partition_filtered = true;
                    spdlog::info("ArrowDatasetBatcher: partition '{}'={} selected {} / {} rows",
                                 partition_column_, partition_value_, part_rows_.size(), num_rows);
                }
            }
        }
    }

    if (!partition_filtered) {
        const auto [train_count, val_end] = FileOrderSplitEnds(num_rows, train_split, val_split);

        if (val_split <= 0.0f && split_phase_ == BatcherPhase::Train && !is_training) split_phase_ = BatcherPhase::Val;
        const int64_t first = split_phase_ == BatcherPhase::Train ? 0 : split_phase_ == BatcherPhase::Val ? train_count : val_end;
        const int64_t end = split_phase_ == BatcherPhase::Train ? train_count : split_phase_ == BatcherPhase::Val ? val_end : num_rows;
        part_rows_.resize(static_cast<size_t>(std::max<int64_t>(0, end - first)));
        std::iota(part_rows_.begin(), part_rows_.end(), static_cast<size_t>(first));
    }

    // Initialize feature/label column indices
    InitializeColumns();
    RowOrderSettings order;
    order.batch_size = OrderBatchSize(batch_size);
    order.shuffle = shuffle;
    order.seed = seed;
    if (balance_classes && is_training && split_phase_ == BatcherPhase::Train && label_col_idx_ >= 0) {
        order.balance_mode = balance_mode;
        order.balance_target = balance_target;
        order.balance_seed = balance_seed;
    }
    SetLoader(order);

    const char* phase_name = split_phase_ == BatcherPhase::Train ? "train" :
        (split_phase_ == BatcherPhase::Val ? "val" : "test");
    spdlog::info("ArrowDatasetBatcher: {} split, {} samples, {} features, batch_size={}, shuffle={}, num_workers={}",
                 phase_name, GetNumSamples(), num_features_, batch_size, shuffle, num_workers_);
}

bool ArrowDatasetBatcher::LabelIsClass() const {
    return label_col_idx_ >= 0 &&
           !(role_transform_ && role_transform_->form == TargetForm::Float && role_transform_->target_width > 0);
}

void ArrowDatasetBatcher::SetLoader(const RowOrderSettings& settings) {
    order_ = RowOrder(settings);
    next_batch_ = 0;
    DropResidentFeatures();  // of the rows read before
    std::vector<int> classes;
    std::vector<float> weights;
    const auto table = dataset_ && !part_rows_.empty() ? dataset_->GetArrowTable() : nullptr;
    if (table && settings.ReadsClasses() && LabelIsClass()) {
        auto read = TableRowClasses(table, label_col_idx_, label_policy_.get(), part_rows_, BatcherPhaseName(split_phase_));
        if (read.ok()) classes = read.MoveValueUnsafe();
        else spdlog::warn("ArrowDatasetBatcher: the classes of the rows could not be read ({})", read.status().ToString());
    }
    if (table && !settings.loader.weight_column.empty())
        weights = TableRowWeights(*table, settings.loader.weight_column, part_rows_);
    order_.SetRows(part_rows_, {classes, {}, weights});
    if (!order_.Note().empty()) spdlog::warn("ArrowDatasetBatcher: {}", order_.Note());
    order_.BeginEpoch();
    if (settings.Balances() || settings.loader.ChangesBatches())
        spdlog::info("ArrowDatasetBatcher: the Data Loader reads {} of {} {} rows as {} rows in {} batches an epoch",
                     order_.UsedRows().empty() ? part_rows_.size() : order_.UsedRows().size(), part_rows_.size(),
                     BatcherPhaseName(split_phase_), order_.Rows(), order_.Batches());
}

void ArrowDatasetBatcher::InitializeColumns() {
    if (!dataset_) return;

    auto schema = dataset_->GetSchema();
    if (!schema) return;

    feature_cols_.clear();
    label_col_idx_ = -1;
    label_col_indices_.clear();

    // The label is the column the caller names; no name is no label. A named
    // column the table lacks is refused: this batcher once read a column with
    // a label-like name (label, class, target, y ...) in its place, and took
    // one by such a name when none was asked for.
    if (!label_column_.empty()) {
        label_col_idx_ = schema->GetFieldIndex(label_column_);
        if (label_col_idx_ < 0) {
            throw std::invalid_argument("ArrowDatasetBatcher: label column '" + label_column_ +
                                        "' is not in the table (columns: " + ColumnNamesOf(*schema) + ")");
        }
    }

    if (label_col_idx_ >= 0) {
        label_col_indices_.push_back(label_col_idx_);
        // Labels are numbers, or texts read through the run's label policy;
        // any other column type used to train every row as class 0 (TOFIX145).
        const auto& label_type = *schema->field(label_col_idx_)->type();
        if (!arrow::is_integer(label_type.id()) && !arrow::is_floating(label_type.id()) &&
            label_type.id() != arrow::Type::BOOL && !(label_policy_ && IsTextLabelType(label_type))) {
            throw std::invalid_argument("ArrowDatasetBatcher: label column '" + label_column_ + "' holds " +
                                        label_type.ToString() +
                                        (IsTextLabelType(label_type) ? "; a text label needs the run's label policy"
                                                                     : "; labels must be numbers"));
        }
    }

    // Second pass: the feature columns. Phase 4's TimeSeriesSplit emits a
    // `__partition__` int8 column which must not leak into the feature tensor.
    SelectFeatureColumns();
    spdlog::info("ArrowDatasetBatcher: {} feature columns, label_col={}",
                 num_features_, label_col_idx_);
}

void ArrowDatasetBatcher::SelectFeatureColumns() {
    const auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    feature_cols_ = NumericBatchFeatureColumns(schema, label_col_indices_, partition_column_, excluded_columns_);
    num_features_ = feature_cols_.size();
    DropResidentFeatures();  // the feature columns changed
}

std::vector<std::string> ArrowDatasetBatcher::FeatureColumnNames() const {
    std::vector<std::string> names;
    const auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    if (!schema) return names;
    for (const int i : feature_cols_) names.push_back(schema->field(i)->name());
    return names;
}

void ArrowDatasetBatcher::ExcludeColumns(const std::vector<std::string>& names) {
    if (names.empty() || !dataset_ || !dataset_->GetSchema()) return;
    const auto schema = dataset_->GetSchema();
    std::vector<std::string> removed;
    for (const std::string& name : names) {
        const int index = schema->GetFieldIndex(name);
        if (index < 0) continue;
        if (std::find(feature_cols_.begin(), feature_cols_.end(), index) == feature_cols_.end())
            continue;  // not a feature (the label, text, already out)
        excluded_columns_.push_back(name);
        removed.push_back(name);
    }
    if (removed.empty()) return;
    SelectFeatureColumns();
    std::string list;
    for (const auto& name : removed) list += (list.empty() ? "" : ", ") + name;
    spdlog::info("ArrowDatasetBatcher: {} column(s) kept out of the features by their roles ({}); {} feature columns",
                 removed.size(), list, num_features_);
}

void ArrowDatasetBatcher::SetTargetColumns(size_t width, const std::string& event_column) {
    if (width < 1) {
        throw std::invalid_argument(
            "ArrowDatasetBatcher regression target width must be at least 1");
    }
    if (!dataset_ || !dataset_->GetSchema() || label_col_idx_ < 0) {
        throw std::invalid_argument(
            "ArrowDatasetBatcher cannot configure regression targets without a primary target");
    }

    auto schema = dataset_->GetSchema();
    label_col_indices_.clear();
    label_col_indices_.push_back(label_col_idx_);
    for (size_t target = 1; target < width; ++target) {
        // A time-to-event target's second column is its event column.
        const bool event = target == 1 && !event_column.empty();
        const std::string name = event ? event_column : label_column_ + "_" + std::to_string(target);
        const int index = schema->GetFieldIndex(name);
        if (index < 0) {
            throw std::invalid_argument(
                event ? "ArrowDatasetBatcher: the event column '" + name + "' is not in the table"
                      : "ArrowDatasetBatcher missing ordered regression target column '" + name + "'");
        }
        label_col_indices_.push_back(index);
    }

    SelectFeatureColumns();
    spdlog::info(
        "ArrowDatasetBatcher: configured {} ordered regression targets and {} features",
        label_col_indices_.size(), num_features_);
}

void ArrowDatasetBatcher::SetRoleTransform(const RoleTransform& transform) {
    if (transform.labels && transform.labels != label_policy_)
        throw std::logic_error("ArrowDatasetBatcher: the role transform's label policy is not the run's policy "
                               "this batcher was made with");
    if (transform.form == TargetForm::OneHot && transform.classes == 0)
        throw std::invalid_argument("ArrowDatasetBatcher: one-hot targets need the number of classes");
    const size_t width = transform.form == TargetForm::Float ? std::max<size_t>(1, transform.target_width) : 1;
    ValidateTableTargetScales("ArrowDatasetBatcher", width, transform.target_offsets, transform.target_scales);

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
                throw std::invalid_argument("ArrowDatasetBatcher: Normalize needs one name per feature column");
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

void ArrowDatasetBatcher::DescribePartition(sample_trace::Facts& facts, bool whole_classes,
                                             const std::vector<double>& requested) const {
    const auto table = dataset_ ? dataset_->GetArrowTable() : nullptr;
    if (!table || table->num_rows() > 4000000) return;
    const auto field = table->schema()->GetFieldByName(kSplitPartitionColumn);
    const auto roles = table->GetColumnByName(kSplitPartitionColumn);
    if (!field || !roles || roles->null_count()) return;
    const auto parts = PartitionValues(table);
    if (parts.empty()) return;
    if (const auto meta = field->metadata()) {
        const auto policy = meta->Get("cyxwiz.partition.method").ValueOr("");
        if (policy == "By class" || policy == "Quantile bins" || policy == "Shuffled" || policy == "Ordered" || policy == "Grouped")
            facts.policy = policy;
    }
    facts.assigned.assign(3, 0);
    for (auto part : parts) if (part >= 0 && part < 3) ++facts.assigned[part];
    // The ordered vector covers the whole prepared source, before rebalancing.
    sample_trace::RecordPartition(facts, parts.data(), parts.size());
    // The already prepared, shared table owns the absolute source positions.
    // Only the training reader that actually used this partition can attest to it.
    if (partition_column_ == kSplitPartitionColumn && partition_value_ == 0 &&
        static_cast<int64_t>(parts.size()) == table->num_rows()) {
        const auto first = table->GetColumnByName("__target_start_index");
        const auto last = table->GetColumnByName("__target_end_index");
        if (first || last) {
            facts.windows = sample_trace::CaptureWindows(parts, [&](int64_t i, int64_t& lo, int64_t& hi) {
                const auto a = WindowIndex(first, i), b = WindowIndex(last, i);
                if (!a || !b) return false;
                lo = *a;
                hi = *b;
                return true;
            });
            ReadWindowGeometry(*table, facts.windows);
        }
        if (whole_classes) {
            // The splitter uses the unencoded class column. Train-only label
            // policies cannot number all held-out classes. Use the same class
            // reader, on a bounded prefix of this in-memory table only.
            sample_trace::GroupCounter groups;
            constexpr int64_t kClassRows = 65536;
            const auto rows = table->Slice(0, std::min(kClassRows, table->num_rows()));
            const auto labels = rows->GetColumnByName(label_column_);
            bool bounded = labels && labels->num_chunks() <= 4096;
            if (bounded && (labels->type()->id() == arrow::Type::STRING ||
                            labels->type()->id() == arrow::Type::LARGE_STRING)) {
                int64_t remaining = 4 * 1024 * 1024;
                for (const auto& chunk : labels->chunks()) {
                    const auto& data = chunk->data()->buffers[2];
                    if (data && data->size() > remaining) { bounded = false; break; }
                    if (data) remaining -= data->size();
                }
            }
            if (bounded) {
                auto ids = WholeClassIdsOfColumn(rows, label_column_);
                if (ids.ok() && static_cast<int64_t>(ids->size()) == rows->num_rows()) {
                    for (size_t i = 0; i < ids->size(); ++i) groups.Add((*ids)[i], parts[i]);
                }
            }
            facts.policy = "Whole classes";
            facts.groups = groups.Finish(facts.policy, facts.assigned[0] + facts.assigned[1] + facts.assigned[2],
                                         requested);
        }
    }
    std::string error;
    if (!label_policy_ || label_policy_->mode != LabelMode::ClassIndex ||
        !label_policy_->num_classes || label_policy_->num_classes > 128 || parts.size() > 250000) return;
    std::vector<std::vector<int64_t>> counts(3, std::vector<int64_t>(label_policy_->num_classes));
    std::vector<int64_t> rows;
    std::vector<double> values;
    for (size_t start = 0; start < parts.size(); start += 4096) {
        rows.clear();
        for (size_t i = start; i < std::min(start + 4096, parts.size()); ++i) rows.push_back(static_cast<int64_t>(i));
        if (!ColumnNumbersAtRows(label_column_, rows, values, error) || values.size() != rows.size()) return;
        for (size_t j = 0; j < values.size(); ++j) {
            const auto part = parts[start+j];
            if (part < 0 || part >= 3) continue;
            if (!std::isfinite(values[j])) return;
            const int id = label_policy_->ClassOf(values[j]);
            if (id < 0 || static_cast<size_t>(id) >= counts[part].size()) return;
            ++counts[part][id];
        }
    }
    facts.classes = std::move(counts);
}

std::vector<std::string> ArrowDatasetBatcher::ClassNames() const {
    // A continuous target's columns hold values, not classes.
    if (!target_form_ || (*target_form_ == TargetForm::Float && !label_col_indices_.empty())) return {};
    if (label_policy_ && !label_policy_->classes.empty()) return label_policy_->AllClassNames();
    // Class numbers from a Text Tokenizer carry their names.
    const auto schema = dataset_ ? dataset_->GetSchema() : nullptr;
    const auto field = schema && !label_column_.empty() ? schema->GetFieldByName(label_column_) : nullptr;
    return field ? ClassNamesOfField(*field) : std::vector<std::string>{};
}

// An empty batch means the epoch is over and nothing else: a failure while
// building a batch throws, so the run fails with the reason instead of ending
// the epoch early (TOFIX223 0.2).
Batch ArrowDatasetBatcher::GetNextBatch() {
    if (part_rows_.empty()) {
        spdlog::warn("ArrowDatasetBatcher::GetNextBatch: No dataset or empty indices");
        return Batch();
    }
    if (IsEpochComplete()) {
        return Batch();
    }

    const auto rows = order_.Batch(next_batch_);
    Batch batch = AssembleBatch({rows.begin(), rows.end()});
    if (batch.trace) batch.trace->origin={backward_history::ReaderKind::Table,order_.Place(),batch.trace->origin.stages};
    ++next_batch_;
    batch.last = IsEpochComplete();
    if (batch.last) token_lengths_.EndPass();
    return batch;
}

void ArrowDatasetBatcher::SkipBatches(size_t batches) {
    if (IsEpochComplete()) return;
    next_batch_ += std::min(batches, order_.Batches() - next_batch_);
    if (IsEpochComplete()) token_lengths_.EndPass();
}

size_t ArrowDatasetBatcher::SourceSampleCount() const {
    return dataset_ ? static_cast<size_t>(dataset_->GetNumRows()) : 0;
}

bool ArrowDatasetBatcher::ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows,
                                           std::vector<std::string>& values, std::string& error) const {
    const auto table = dataset_ ? dataset_->GetArrowTable() : nullptr;
    const auto chunked = table ? table->GetColumnByName(column) : nullptr;
    if (!chunked) {
        error = "the table has no column '" + column + "'";
        return false;
    }
    for (const int64_t row : rows) {
        if (row < 0 || row >= chunked->length()) {
            error = "row " + std::to_string(row) + " is outside the table";
            return false;
        }
    }
    ColumnTextAt(*chunked, 0, rows, values);
    return true;
}

bool ArrowDatasetBatcher::ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows,
                                              std::vector<double>& values, std::string& error) const {
    const auto table = dataset_ ? dataset_->GetArrowTable() : nullptr;
    const auto chunked = table ? table->GetColumnByName(column) : nullptr;
    if (!chunked) {
        error = "the table has no column '" + column + "'";
        return false;
    }
    for (const int64_t row : rows) {
        if (row < 0 || row >= chunked->length()) {
            error = "row " + std::to_string(row) + " is outside the table";
            return false;
        }
    }
    values.clear();
    ColumnNumbersAt(*chunked, 0, rows, values);
    return true;
}

bool ArrowDatasetBatcher::VisitPartColumns(const std::vector<std::string>& columns, const PartColumnsVisitor& visit,
                                           std::string& error) const {
    const auto table = dataset_ ? dataset_->GetArrowTable() : nullptr;
    if (!table) {
        error = "the table is not loaded";
        return false;
    }
    std::vector<std::shared_ptr<arrow::ChunkedArray>> read;
    for (const std::string& column : columns) {
        read.push_back(table->GetColumnByName(column));
        if (!read.back()) {
            error = "the table has no column '" + column + "'";
            return false;
        }
    }
    // The table is in memory: the whole part in one piece, in row order.
    return visit(read, std::vector<int64_t>(part_rows_.begin(), part_rows_.end()), error);
}

std::optional<Batch> ArrowDatasetBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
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

std::optional<BatcherPhase> ArrowDatasetBatcher::SourceSamplePart(size_t index) const {
    // This batcher holds one part of the split.
    return std::binary_search(part_rows_.begin(), part_rows_.end(), index) ? std::optional<BatcherPhase>(split_phase_)
                                                                           : std::nullopt;
}

std::optional<std::vector<size_t>> ArrowDatasetBatcher::TrainSourceItems() const {
    if (split_phase_ != BatcherPhase::Train || !dataset_) return std::nullopt;
    return part_rows_;
}

void ArrowDatasetBatcher::RefuseMissingValues(const std::shared_ptr<arrow::Table>& table) const {
    if (missing_values_checked_) return;
    std::vector<MissingColumn> columns;
    for (const int col : feature_cols_) {
        if (col < 0 || col >= table->num_columns()) continue;
        const auto& name = table->schema()->field(col)->name();
        const auto& column = *table->column(col);
        const auto nans = NanCells(column, &name);
        columns.push_back({name, column.null_count() + nans, false, false, nans, false});
    }
    std::vector<int> labels = label_col_indices_;
    if (labels.empty() && label_col_idx_ >= 0) labels.push_back(label_col_idx_);
    for (const int col : labels) {
        if (col < 0 || col >= table->num_columns()) continue;
        columns.push_back(CountMissingColumn(table->schema()->field(col)->name(), *table->column(col), true));
    }
    ThrowIfMissingValues("ArrowDatasetBatcher", columns, table->num_rows());
    missing_values_checked_ = true;
}

// These rows as one batch: features (device-resident when they fit),
// Normalize, the label form and the inspection. Throws when the rows cannot
// be read as a batch.
Batch ArrowDatasetBatcher::AssembleBatch(std::vector<int64_t> rows) {
    Batch batch;
    const size_t actual_batch_size = rows.size();
    {
        if (num_features_ == 0) {
            throw std::runtime_error("ArrowDatasetBatcher: the table has no numeric feature columns");
        }

        if (actual_batch_size == 0)
            throw std::runtime_error("ArrowDatasetBatcher: empty batch data (rows 0)");
        batch.size = actual_batch_size;
        batch.row_ids = std::move(rows);
        const int64_t* const batch_rows = batch.row_ids.data();

        // Get Arrow table
        auto table = dataset_->GetArrowTable();
        if (!table) {
            throw std::runtime_error("ArrowDatasetBatcher: the dataset holds no table");
        }
        RefuseMissingValues(table);

        int64_t num_rows = table->num_rows();
        int num_cols = table->num_columns();

        if (batch_inspection_enabled_) {
            PopulateBatchInspection(
                batch,
                table,
                feature_cols_,
                label_col_indices_,
                batch.row_ids,
                0,
                actual_batch_size);
        }

        // A label is read in the run's target form; without one it is not
        // read (no form is guessed).
        if (label_col_idx_ >= 0 && !target_form_)
            throw std::runtime_error("ArrowDatasetBatcher: the label column '" + label_column_ +
                                     "' has no target form: the run's role transform was not set before the "
                                     "first batch");
        const bool float_targets = target_form_ == TargetForm::Float;
        // A mapped binary target also needs the policy's integer class IDs.
        std::vector<int32_t> batch_labels(!float_targets || label_policy_ ? actual_batch_size : 0, 0);
        const size_t regression_target_width =
            std::max<size_t>(1, label_col_indices_.size());
        if (float_targets)
            batch.labels = Tensor({actual_batch_size, regression_target_width}, DataType::Float32);
        float* const batch_labels_float = float_targets ? batch.labels.MutableData<float>() : nullptr;

        // The batch's rows from the device-resident features (TOFIX178 S0-b):
        // converted and normalised once per run, one lookup on the device per
        // batch instead of a host gather, a copy and an upload.
        bool resident = false;
        std::vector<int32_t> counts;
        auto& sample = batch.loader;
        sample.allowed = num_workers_;
        sample.columns = static_cast<int>(feature_cols_.size());
        sample.helpers = 0;
        if (PrepareResidentFeatures(table, sample)) {
            std::vector<int32_t> positions(actual_batch_size);
            resident = true;
            for (size_t b = 0; b < actual_batch_size && resident; ++b) {
                const int64_t row = batch_rows[b];
                const int32_t position = row >= 0 && static_cast<size_t>(row) < resident_position_.size()
                                             ? resident_position_[static_cast<size_t>(row)]
                                             : -1;
                resident = position >= 0;
                positions[b] = position;
            }
            if (resident && token_lengths_.Active()) {
                counts.resize(actual_batch_size);
                for (size_t b = 0; b < actual_batch_size; ++b)
                    counts[b] = resident_lengths_[static_cast<size_t>(positions[b])];
            }
            if (resident && !resident_host_.empty()) {
                // ArrayFire's CPU backend: the rows are already float and
                // normalised in memory; one contiguous copy per row.
                batch.data = Tensor({actual_batch_size, num_features_}, DataType::Float32);
                float* const rows_data = batch.data.MutableData<float>();
                for (size_t b = 0; b < actual_batch_size; ++b) {
                    std::copy_n(resident_host_.data() + static_cast<size_t>(positions[b]) * num_features_,
                                num_features_, rows_data + b * num_features_);
                }
                RecordBatchUpload(kUploader, "features", BatchUploadReason::Batch, batch.data.Shape(), DataType::Float32);
            } else if (resident) {
                RecordBatchUpload(kUploader, "row positions", BatchUploadReason::Index, {actual_batch_size},
                                  DataType::Int32);
                const af::array on_device(static_cast<dim_t>(actual_batch_size), positions.data());
                batch.data = Tensor::FromSemanticArray(
                    af::lookup(resident_features_.GetSemanticArray(), on_device, 0),
                    {actual_batch_size, num_features_});
            }
        }
        sample.resident = resident;
        if (!resident) {
            batch.data = Tensor({actual_batch_size, num_features_}, DataType::Float32);
            float* const values = batch.data.MutableData<float>();
            GatherFeatures(table, batch_rows, actual_batch_size, values, sample);
            // The real tokens of each row, from the ids before Normalize
            if (token_lengths_.Active())
                counts = token_lengths_.Count(values, actual_batch_size, num_features_, batch_rows, false);
            normalize_.Apply(values, batch.data.NumElements(), num_features_);
            RecordBatchUpload(kUploader, "features", BatchUploadReason::Batch, batch.data.Shape(), DataType::Float32);
        }

        if (TakeTrace(actual_batch_size)) try {
            auto trace=std::make_shared<backward_history::BatchReceipt>();
            trace->rows=batch.row_ids;
            const auto start=table->GetColumnByName("__target_start_index");
            const auto end=table->GetColumnByName("__target_end_index");
            const auto segment=table->GetColumnByName("__segment_id");
            if (start && end && start->type()->id()==arrow::Type::INT64 && end->type()->id()==arrow::Type::INT64) {
                sample_trace::WindowAudit geometry;
                ReadWindowGeometry(*table, geometry);
                trace->Add("Forecast window","Source indices","Prepared window",[&](size_t i) {
                    const auto row=batch_rows[i];
                    const auto a=WindowIndex(start,row), b=WindowIndex(end,row), seg=WindowIndex(segment,row);
                    if (!a || !b) return std::string("Target span unavailable");
                    std::string detail;
                    const sample_trace::WindowSpan span{row, *a, *b, -2};
                    const auto history = sample_trace::HistoryStart(geometry, span);
                    if (history >= 0)
                        detail = "Input " + std::to_string(history) + " to " +
                                 std::to_string(sample_trace::HistoryEnd(geometry, span)) + "   ";
                    return detail+"Target "+std::to_string(*a)+" to "+std::to_string(*b)+
                           (seg?"   Segment "+std::to_string(*seg):"");
                });
            }
            trace->Table(num_features_,resident?"Resident lookup":"Gathered for this batch",
                         normalize_.active,float_targets && !target_scales_.empty());
            if (!counts.empty()) {
                const auto tokens=table->GetColumnByName("tok_0");
                trace->Add("Tokenization","Encoded IDs",std::to_string(num_features_)+" positions",[&](size_t i) {
                    auto n=tokens?TokenOriginBuffer::Original(*tokens,batch_rows[i],num_features_):std::nullopt;
                    if (!n || *n==UINT32_MAX || std::min<size_t>(*n,num_features_)!=static_cast<size_t>(counts.at(i)))
                        return std::string("Original token count unavailable. Truncation unknown.");
                    return std::to_string(*n)+" encoded   "+std::to_string(counts[i])+" kept   "+
                        std::to_string(*n-counts[i])+" truncated";
                });
                trace->Tokens(counts,num_features_);
            }
            batch.trace=std::move(trace);
        } catch (...) { /* Optional metadata cannot change the batch. */ }
        if (!counts.empty()) {
            for (auto& n:counts) if (!n) n=1;
            batch.lengths=token_lengths_.Upload(counts);
        }

        // The label and any further regression targets through the one typed
        // reader the features use: every number type and bool, any chunking
        // (a uint64 label, or a bool label in scalar mode, was read as 0).
        // Missing cells were refused before the first batch.
        const auto gather_target = [&](int column_index, size_t t) {
            const auto& name = table->schema()->field(column_index)->name();
            const auto nans = GatherTargetColumn("ArrowDatasetBatcher", name, *table->column(column_index),
                                                 batch_rows, actual_batch_size, num_rows, batch_labels_float + t,
                                                 regression_target_width, target_offsets_, target_scales_, t);
            if (nans > 0)
                ThrowIfMissingValues("ArrowDatasetBatcher", {{name, nans, true, true, nans, false}}, num_rows);
        };
        if (label_col_idx_ >= 0 && label_col_idx_ < num_cols && label_policy_) {
            // Each label cell's class through the run's label policy (a text,
            // or a number it renumbers); missing cells were refused above.
            const auto& column = table->column(label_col_idx_);
            ClassesOfRows(*label_policy_, *column, batch_rows, actual_batch_size, batch_labels.data(),
                          BatcherPhaseName(split_phase_));
            if (float_targets) {
                for (size_t b = 0; b < actual_batch_size; ++b)
                    batch_labels_float[b * regression_target_width] =
                        target_scales_.empty() ? static_cast<float>(batch_labels[b])
                                               : TableTargetValue("ArrowDatasetBatcher", label_column_, batch_labels[b],
                                                                  target_offsets_[0], target_scales_[0]);
            }
        } else if (label_col_idx_ >= 0 && label_col_idx_ < num_cols) {
            RequireNumberColumns("ArrowDatasetBatcher", *table, {label_col_idx_}, "label", /*allow_bool=*/true);
            const auto& column = table->column(label_col_idx_);
            if (column && column->num_chunks() > 0) {
                if (float_targets) {
                    gather_target(label_col_idx_, 0);
                } else {
                    const auto nans = GatherClassColumn("ArrowDatasetBatcher", label_column_, *column,
                                                        batch_rows, actual_batch_size, num_rows, batch_labels.data());
                    if (nans > 0)
                        ThrowIfMissingValues("ArrowDatasetBatcher", {{label_column_, nans, true, true, nans, false}},
                                             num_rows);
                }
            }
        }

        if (float_targets && label_col_indices_.size() > 1) {
            RequireNumberColumns("ArrowDatasetBatcher", *table,
                                 std::vector<int>(label_col_indices_.begin() + 1, label_col_indices_.end()), "target");
            for (size_t target = 1; target < label_col_indices_.size(); ++target) {
                const int column_index = label_col_indices_[target];
                if (column_index < 0 || column_index >= num_cols) continue;
                gather_target(column_index, target);
            }
        }

        // Create labels tensor
        // Float labels [batch, target_width] are used for regression and
        // scalar binary classification. This mode takes precedence over one-hot.
        if (float_targets) {
            RecordBatchUpload(kUploader, "labels", BatchUploadReason::Batch, batch.labels.Shape(), DataType::Float32);
        } else if (target_form_ == TargetForm::ClassIndex && !batch_labels.empty()) {
            batch.labels = HostBatchTensor(kUploader, "labels", {actual_batch_size}, batch_labels.data(), DataType::Int32);
        } else if (target_form_ == TargetForm::OneHot && !batch_labels.empty()) {
            OneHotElements("ArrowDatasetBatcher", actual_batch_size, num_classes_);
            batch.labels = Tensor({actual_batch_size, num_classes_}, DataType::Float32);
            float* const values = batch.labels.MutableData<float>();
            for (size_t i = 0; i < batch_labels.size(); ++i) {
                const int label = batch_labels[i];
                CheckClassLabelInWidth("ArrowDatasetBatcher", label, num_classes_);
                values[i * num_classes_ + static_cast<size_t>(label)] = 1.0f;
            }
            RecordBatchUpload(kUploader, "labels", BatchUploadReason::Batch, batch.labels.Shape(), DataType::Float32);
        }

        return batch;
    }
}

// Converts the feature columns of `rows` to float into `out` ([count, num_features_],
// row-major): the batcher's one conversion, per batch or once for the resident copy.
void ArrowDatasetBatcher::GatherFeatures(const std::shared_ptr<arrow::Table>& table, const int64_t* rows,
                                         size_t count, float* out, LoaderSample& sample) const {
    const auto start = std::chrono::steady_clock::now();
    const int64_t num_rows = table->num_rows();
    const int num_cols = table->num_columns();
    auto process_feature_range = [&](size_t feat_begin, size_t feat_end) {
        for (size_t feat_idx = feat_begin; feat_idx < feat_end; ++feat_idx) {
            int col_idx = feature_cols_[feat_idx];

            if (col_idx < 0 || col_idx >= num_cols) {
                spdlog::warn("ArrowDatasetBatcher: Invalid col_idx={} (num_cols={})", col_idx, num_cols);
                continue;
            }

            auto column = table->column(col_idx);
            if (!column || column->num_chunks() == 0) {
                spdlog::warn("ArrowDatasetBatcher: Null or empty column at idx={}", col_idx);
                continue;
            }
            GatherNumberColumn(*column, rows, count, num_rows, out + feat_idx, num_features_);
        }
    };

    // Checked here, on the calling thread: a throw inside a worker thread would
    // end the process.
    RequireNumberColumns("ArrowDatasetBatcher", *table, feature_cols_, "feature");

    if (num_workers_ > 1 && feature_cols_.size() > 1) {
        size_t worker_count = std::min(static_cast<size_t>(num_workers_), feature_cols_.size());
        size_t chunk_size = (feature_cols_.size() + worker_count - 1) / worker_count;
        std::vector<std::jthread> workers;
        workers.reserve(worker_count);
        for (size_t worker = 0; worker < worker_count; ++worker) {
            size_t begin = worker * chunk_size;
            size_t end = std::min(feature_cols_.size(), begin + chunk_size);
            if (begin >= end) break;
            workers.emplace_back(process_feature_range, begin, end);
        }
        for (auto& worker : workers) worker.join();
        sample.helpers = std::max(sample.helpers, static_cast<int>(workers.size()));
    } else {
        process_feature_range(0, feature_cols_.size());
    }
    sample.conversion_ms = std::max(0.f, sample.conversion_ms) + std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

void ArrowDatasetBatcher::NormalizeInPlace(std::vector<float>& values) const {
    normalize_.Apply(values.data(), values.size(), num_features_);
}

void ArrowDatasetBatcher::DropResidentFeatures() {
    resident_tried_ = false;
    resident_features_ = Tensor();
    resident_host_.clear();
    resident_host_.shrink_to_fit();
    resident_position_.clear();
    resident_lengths_.clear();
}

bool ArrowDatasetBatcher::PrepareResidentFeatures(const std::shared_ptr<arrow::Table>& table, LoaderSample& sample) {
    if (resident_tried_) return !resident_position_.empty();
    resident_tried_ = true;
    if (!device_resident_features_ || part_rows_.empty() || num_features_ == 0) return false;
    // Of a share or one batch, only those rows: the others are never read.
    const auto used = order_.UsedRows();
    const std::vector<int64_t> resident = used.empty() ? std::vector<int64_t>(part_rows_.begin(), part_rows_.end())
                                                       : std::vector<int64_t>(used.begin(), used.end());
    const size_t rows = resident.size();
    if (rows > std::vector<float>().max_size() / num_features_) return false;
    const uint64_t bytes = static_cast<uint64_t>(rows) * num_features_ * sizeof(float);
    const uint64_t budget = ResidentDataBudgetBytes();
    // Too large for the device: the converted rows can still stay in memory
    // (a quarter of the data budget, as on the CPU backend), so a batch is one
    // contiguous copy per row and an upload, not a gather over every column
    // (TOFIX178 0.6: 8000 TF-IDF columns took 24 ms a batch to gather).
    const bool on_host = af::getActiveBackend() != AF_BACKEND_CPU && bytes > budget &&
                         bytes <= DataBudgetBytes() / 4;
    if (rows > static_cast<size_t>(std::numeric_limits<int32_t>::max()) || (bytes > budget && !on_host)) {
        spdlog::info("ArrowDatasetBatcher: {} rows x {} features ({:.1f} MB) are prepared per batch (device budget "
                     "{:.1f} MB, memory budget {:.1f} MB)",
                     rows, num_features_, bytes / 1048576.0, budget / 1048576.0, DataBudgetBytes() / 4 / 1048576.0);
        return false;
    }
    try {
        std::vector<float> values(rows * num_features_, 0.0f);
        GatherFeatures(table, resident.data(), rows, values.data(), sample);
        sample.prepared = true;
        if (token_lengths_.Active())
            resident_lengths_ = token_lengths_.Count(values.data(), rows, num_features_, resident.data(), false);
        NormalizeInPlace(values);
        std::vector<int32_t> position(static_cast<size_t>(table->num_rows()), -1);
        for (size_t i = 0; i < rows; ++i) {
            const int64_t row = resident[i];
            if (row >= 0 && row < table->num_rows()) position[static_cast<size_t>(row)] = static_cast<int32_t>(i);
        }
        if (on_host || af::getActiveBackend() == AF_BACKEND_CPU) {
            // The CPU backend's device memory is this memory; a per-batch
            // device lookup there is slower than copying the rows (S0-b bench).
            resident_host_ = std::move(values);
        } else {
            // Sent to the device in row order and laid out there, once. The
            // run reads only the device rows, so no copy of them stays in
            // host memory for the run (a Tensor built from the host values
            // kept one, as large as the data, beside the device's).
            const af::array in_row_order(static_cast<dim_t>(values.size()), values.data());
            Tensor features = Tensor::FromRowMajorFlatArray(in_row_order, {rows, num_features_});
            (void)features.GetSemanticArray();
            RecordBatchUpload(kUploader, "features", BatchUploadReason::Resident, {rows, num_features_},
                              DataType::Float32);
            resident_features_ = std::move(features);
        }
        resident_position_ = std::move(position);
        if (on_host)
            spdlog::info("ArrowDatasetBatcher: {} rows x {} features ({:.1f} MB) converted once and kept in memory "
                         "for the run (over the device budget of {:.1f} MB); each batch is copied and uploaded",
                         rows, num_features_, bytes / 1048576.0, budget / 1048576.0);
        else
            spdlog::info("ArrowDatasetBatcher: {} rows x {} features ({:.1f} MB) on the device for the run",
                         rows, num_features_, bytes / 1048576.0);
        return true;
    } catch (const TokenPaddingError&) {
        throw;
    } catch (const std::exception& e) {
        spdlog::warn("ArrowDatasetBatcher: the features could not stay on the device ({}); batches are "
                     "prepared per batch", e.what());
        DropResidentFeatures();
        resident_tried_ = true;
        return false;
    }
}

} // namespace cyxwiz
