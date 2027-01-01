// Headless training preparation shared by every host (TOFIX118 P2): the
// label/target/feature-width reconciliation and the supplied-role and
// sequence-column checks that the Engine runs before a graph trains.
// GraphDatasetCatalog lets the Engine (DataRegistry) and a Server Node
// (its job's files) run identical checks.
#include "graph_training_prep.h"

#include "arrow_dataset.h"
#include "column_role_exclusions.h"
#include "graph_compiler_dataset_hooks.h"
#include "label_column_resolver.h"
#include "parquet_backed_dataset.h"
#include "sparse_feature_dataset.h"
#include "split_partitioning.h"
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <optional>
#include <unordered_set>

namespace cyxwiz {

using gui::MLNode;
using gui::NodeType;

namespace {

void SetBlockedStatus(LaunchBlock& result, std::string title, std::string detail) {
    result.title = std::move(title);
    result.detail = std::move(detail);
    result.error_message = result.detail.empty() ? result.title : result.detail;
}

}  // namespace

std::string FindGraphDatasetName(const std::vector<MLNode>& nodes) {
    for (const auto& node : nodes) {
        if (node.type != NodeType::DataInput) {
            continue;
        }
        auto it = node.parameters.find("dataset_name");
        if (it != node.parameters.end() && !it->second.empty()) {
            return it->second;
        }
        it = node.parameters.find("dataset");
        if (it != node.parameters.end() && !it->second.empty()) {
            return it->second;
        }
    }
    return {};
}

std::string FindGraphLabelColumn(
    const std::vector<MLNode>& nodes,
    const std::string& dataset_name,
    int data_source_node_id) {

    const MLNode* fallback_data_input = nullptr;
    for (const auto& node : nodes) {
        if (node.type != NodeType::DataInput) {
            continue;
        }

        if (node.id == data_source_node_id) {
            auto label_it = node.parameters.find("label_column");
            if (label_it != node.parameters.end() && !label_it->second.empty()) {
                return label_it->second;
            }
            return {};
        }

        if (!fallback_data_input) {
            fallback_data_input = &node;
        }

        auto dataset_it = node.parameters.find("dataset_name");
        if (dataset_it == node.parameters.end() || dataset_it->second.empty()) {
            dataset_it = node.parameters.find("dataset");
        }
        if (!dataset_name.empty() &&
            dataset_it != node.parameters.end() &&
            dataset_it->second == dataset_name) {
            auto label_it = node.parameters.find("label_column");
            if (label_it != node.parameters.end() && !label_it->second.empty()) {
                return label_it->second;
            }
            return {};
        }
    }

    if (fallback_data_input) {
        auto label_it = fallback_data_input->parameters.find("label_column");
        if (label_it != fallback_data_input->parameters.end() &&
            !label_it->second.empty()) {
            return label_it->second;
        }
    }
    return {};
}

namespace {

// The name the steps that take the label as their `label_col` write it out
// under (Text Tokenizer, Count / TF-IDF Vectorizer, the projection steps).
constexpr const char* kStepLabelOutputColumn = "y";

// A step of the graph takes `label` as its label column.
bool AStepTakesLabel(const std::vector<MLNode>* nodes, const std::string& label) {
    if (!nodes || label.empty()) return false;
    for (const auto& node : *nodes) {
        const auto taken = node.parameters.find("label_col");
        if (taken != node.parameters.end() && taken->second == label) return true;
    }
    return false;
}

}  // namespace

RuntimeLabelColumn ResolveRuntimeLabelColumn(
    const std::string& dataset_name,
    const std::string& requested_label,
    const cyxwiz::TrainingConfiguration& config,
    const std::vector<MLNode>* nodes) {
    if (auto sparse_ds = GraphSparseDataset(dataset_name)) {
        if (!requested_label.empty() &&
            requested_label == sparse_ds->GetLabelName()) {
            return {requested_label, {}};
        }
        return {sparse_ds->GetLabels() ? sparse_ds->GetLabelName() : requested_label, {}};
    }
    auto arrow_ds = GraphArrowDataset(dataset_name);
    auto parquet_ds = GraphParquetDataset(dataset_name);
    auto schema = arrow_ds ? arrow_ds->GetSchema()
        : parquet_ds ? parquet_ds->GetSchema()
        : nullptr;
    if (!schema) return {requested_label, {}};

    const auto has = [&schema](const std::string& column) {
        return !column.empty() && schema->GetFieldByName(column) != nullptr;
    };
    if (has(requested_label)) return {requested_label, {}};

    // A target the graph makes is read under the name its step declares.
    if (config.target.IsGeneratedByGraph()) {
        return {has(config.target.primary_column) ? config.target.primary_column : requested_label, {}};
    }
    // A step that took the label wrote it out as `y`.
    if (has(kStepLabelOutputColumn) && AStepTakesLabel(nodes, requested_label)) {
        spdlog::info("Training reads the label '{}' as '{}' from '{}': a step before the Data Split wrote it out "
                     "under that name",
                     requested_label, kStepLabelOutputColumn, dataset_name);
        return {kStepLabelOutputColumn, {}};
    }
    if (requested_label.empty()) return {};

    // The table lacks the label the graph names. It is never replaced by
    // another column (training once took the first column named label, class,
    // target, y, digit or category, so a renamed `price` trained on
    // `category`).
    if (config.target.origin == cyxwiz::TargetOrigin::DatasetColumn && config.target.required_by_objective) {
        return {{}, "The label column '" + requested_label + "' is not in '" + dataset_name + "' (columns: " +
                        cyxwiz::ColumnNamesOf(*schema) + "). Pick the Label column on the Data Input, or on the "
                        "Data Split when a step before it makes or renames the label."};
    }
    spdlog::warn("Training: the label column '{}' is not in '{}'; no loss needs it, so the run reads no label",
                 requested_label, dataset_name);
    return {};
}

void ReconcileRuntimeDatasetTarget(
    cyxwiz::TrainingConfiguration& config,
    const std::string& resolved_label,
    const std::string& dataset_name) {
    // A label no loss reads is no input either, by the name a step gave it.
    if (config.target.origin == TargetOrigin::Input && !resolved_label.empty())
        KeepOutColumn(resolved_label, config.excluded_feature_columns);
    // An empty label is a run that reads no label column (no loss needs the
    // one the graph named): the target then names no column either.
    if (config.target.origin != cyxwiz::TargetOrigin::DatasetColumn ||
        config.target.primary_column == resolved_label) {
        return;
    }

    spdlog::info(
        "StartTrainingFromGraph: reconciled runtime target column '{}' -> "
        "'{}' for dataset '{}'",
        config.target.primary_column.empty()
            ? "<none>"
            : config.target.primary_column,
        resolved_label.empty() ? "<none>" : resolved_label,
        dataset_name);
    config.target.primary_column = resolved_label;
}

std::string ReadTrainedTable(cyxwiz::TrainingConfiguration& config, const std::string& dataset_name,
                             const std::string& label_column, const std::vector<MLNode>& nodes) {
    const auto label = ResolveRuntimeLabelColumn(dataset_name, label_column, config, &nodes);
    if (!label.error.empty()) return label.error;
    config.dataset_name = dataset_name;
    config.dataset_roles.train.dataset_name = dataset_name;
    config.dataset_roles.train.label_column = label.column;
    ReconcileRuntimeDatasetTarget(config, label.column, dataset_name);
    return {};
}

void ReconcileRuntimeTabularFeatureWidth(
    const std::string& dataset_name,
    const std::string& label_column,
    cyxwiz::TrainingConfiguration& config) {
    // Pins with names have a width each.
    if (config.sequence_batch.enabled || config.is_time_series || config.HasFields()) return;

    if (auto sparse_ds = GraphSparseDataset(dataset_name)) {
        const size_t feature_count = static_cast<size_t>(
            sparse_ds->GetNumFeatures());
        if (feature_count > 0 && config.input_size != feature_count) {
            spdlog::warn(
                "StartTrainingFromGraph: corrected compiled sparse input "
                "width {} -> {} from CSR artifact '{}'",
                config.input_size, feature_count, dataset_name);
            config.input_shape = {feature_count};
            config.input_size = feature_count;
        }
        return;
    }

    // No label, or one the table lacks: nothing to reconcile (no label is guessed).
    const std::shared_ptr<arrow::Schema> schema = TabularDatasetSchema(dataset_name);
    if (!schema || (config.target.origin != TargetOrigin::Input &&
                    (label_column.empty() || schema->GetFieldIndex(label_column) < 0)))
        return;

    const size_t feature_count = TabularModelInputNames(dataset_name, label_column, config).size();
    if (feature_count == 0 || config.input_size == feature_count) return;

    spdlog::warn(
        "StartTrainingFromGraph: corrected compiled tabular input width "
        "{} -> {} from runtime schema for dataset '{}'",
        config.input_size, feature_count, dataset_name);
    config.input_shape = {feature_count};
    config.input_size = feature_count;
}

std::shared_ptr<arrow::Schema> TabularDatasetSchema(const std::string& dataset_name) {
    if (auto arrow_ds = GraphArrowDataset(dataset_name)) return arrow_ds->GetSchema();
    if (auto parquet_ds = GraphParquetDataset(dataset_name)) return parquet_ds->GetSchema();
    return nullptr;
}

std::vector<std::string> TabularModelInputNames(const std::string& dataset_name, const std::string& label_column,
                                                const TrainingConfiguration& config) {
    if (config.HasFields()) return {};  // each pin reads columns of its own
    const std::shared_ptr<arrow::Schema> schema = TabularDatasetSchema(dataset_name);
    if (!schema) return {};
    return TrainingFeatureColumnNames(config, schema, label_column);
}

std::string DefaultSequenceColumn(const std::string& value,
                                  const char* fallback) {
    return value.empty() ? std::string(fallback) : value;
}

std::shared_ptr<arrow::Schema> FindGraphDatasetSchema(
    const std::string& dataset_name) {
    if (auto schema = TabularDatasetSchema(dataset_name)) return schema;
    if (auto sparse_ds = GraphSparseDataset(dataset_name)) {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        fields.reserve(static_cast<size_t>(sparse_ds->GetNumFeatures()) + 1);
        const auto& names = sparse_ds->GetFeatureNames();
        for (int64_t feature = 0;
             feature < sparse_ds->GetNumFeatures(); ++feature) {
            fields.push_back(arrow::field(
                names.empty()
                    ? "feature_" + std::to_string(feature)
                    : names[static_cast<size_t>(feature)],
                arrow::float32(), false));
        }
        if (const auto& labels = sparse_ds->GetLabels()) {
            fields.push_back(arrow::field(
                sparse_ds->GetLabelName(), labels->type()));
        }
        return arrow::schema(std::move(fields));
    }
    return nullptr;
}

bool IsInternalRoleColumn(const std::string& name) {
    return name.rfind("__", 0) == 0;
}

// A role's label field: the column it names, null when it names none or the
// table lacks it (no other column stands in for it).
std::shared_ptr<arrow::Field> ResolveRoleLabelField(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& requested_label) {
    if (!schema || requested_label.empty()) return nullptr;
    return schema->GetFieldByName(requested_label);
}

// The same column selection as the numeric batchers. Extra targets follow
// the label by contract, irrespective of their physical column positions.
std::vector<std::shared_ptr<arrow::Field>> RoleFeatureFields(
    const std::shared_ptr<arrow::Schema>& schema, const std::string& label_name,
    const TrainingConfiguration& config) {
    std::vector<int> targets;
    if (!label_name.empty()) {
        std::vector<std::string> names = TrainingTargetColumns(config, label_name);
        // A loss on the rows themselves reads no label, and the label is no input.
        if (names.empty()) names.push_back(label_name);
        for (const auto& name : names) {
            const int index = schema->GetFieldIndex(name);
            if (index >= 0) targets.push_back(index);
        }
    }
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (int index : NumericBatchFeatureColumns(schema, targets, kSplitPartitionColumn, config.excluded_feature_columns))
        fields.push_back(schema->field(index));
    return fields;
}
std::string LowerAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool IsStableIdentifierColumnName(const std::string& name) {
    const std::string lower = LowerAscii(name);
    if (lower == "id" || lower == "uid" || lower == "uuid" ||
        lower == "row_id" || lower == "record_id" ||
        lower == "sample_id" || lower == "example_id" ||
        lower == "instance_id") {
        return true;
    }
    return lower.size() > 3 &&
           lower.compare(lower.size() - 3, 3, "_id") == 0;
}

std::string FindSharedStableIdentifierColumn(
    const std::shared_ptr<arrow::Schema>& train_schema,
    const std::shared_ptr<arrow::Schema>& role_schema,
    const std::string& train_label_name,
    const std::string& role_label_name) {
    if (!train_schema || !role_schema) return {};
    for (int i = 0; i < train_schema->num_fields(); ++i) {
        auto train_field = train_schema->field(i);
        if (!train_field) continue;
        const std::string& name = train_field->name();
        if (name == train_label_name || IsInternalRoleColumn(name) ||
            !IsStableIdentifierColumnName(name)) {
            continue;
        }
        auto role_field = role_schema->GetFieldByName(name);
        if (role_field && name != role_label_name &&
            train_field->type()->Equals(role_field->type())) {
            return name;
        }
    }
    return {};
}

namespace {
// Keep only the training keys. Check each supplied key as it arrives so a
// confirmed overlap can stop the scan, including later Parquet row groups.
struct OverlapScan {
    std::unordered_set<std::string> training;
    std::optional<std::string> match;
    bool missing_id = false;
    bool limit_exceeded = false;

    void Accept(std::string key, bool building) {
        if (building) training.insert(std::move(key));
        else if (training.contains(key)) match = std::move(key);
    }
};

bool ScanIdentifiers(const std::shared_ptr<arrow::ChunkedArray>& column,
                     OverlapScan& scan, bool building) {
    if (!column) return false;
    for (const auto& chunk : column->chunks()) {
        for (int64_t i = 0; i < chunk->length(); ++i) {
            if (chunk->IsNull(i)) {
                scan.missing_id = true;
                continue;
            }
            const auto scalar = chunk->GetScalar(i);
            if (!scalar.ok()) return false;
            scan.Accept((*scalar)->ToString(), building);
            if (scan.match) return true;
        }
    }
    return true;
}

bool ScanExactRows(const std::shared_ptr<arrow::Table>& table,
                   const std::vector<std::string>& names, OverlapScan& scan, bool building) {
    if (!table || names.empty()) return false;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    columns.reserve(names.size());
    for (const auto& name : names) {
        auto column = table->GetColumnByName(name);
        if (!column) return false;
        columns.push_back(std::move(column));
    }
    for (int64_t row = 0; row < table->num_rows(); ++row) {
        std::string signature;
        for (const auto& column : columns) {
            // Each column can have different chunk boundaries. Arrow resolves
            // the row without restarting a linear scan at chunk zero.
            const auto scalar = column->GetScalar(row);
            if (!scalar.ok()) return false;
            if (!(*scalar)->is_valid) {
                signature += '-';
                continue;
            }
            // Distinguish null, empty strings and literal "<null>" labels.
            const auto value = (*scalar)->ToString();
            signature += std::to_string(value.size());
            signature += ':';
            signature += value;
        }
        scan.Accept(std::move(signature), building);
        if (scan.match) return true;
    }
    return true;
}

bool ScanDatasetKeys(const std::string& dataset, const std::string& id,
                     const std::vector<std::string>& columns, int64_t limit,
                     OverlapScan& scan, bool building, std::string& reason) {
    const auto scan_table = [&](const std::shared_ptr<arrow::Table>& table) {
        if (id.empty()) return ScanExactRows(table, columns, scan, building);
        return table && ScanIdentifiers(table->GetColumnByName(id), scan, building);
    };
    const auto too_many = [&](int64_t count) {
        if (count <= limit) return false;
        scan.limit_exceeded = true;
        reason = id.empty() ? "row count exceeds bounded exact-row scan limit"
                            : "row count exceeds bounded identifier scan limit";
        return true;
    };
    if (auto data = GraphArrowDataset(dataset)) {
        if (too_many(data->GetNumRows())) return false;
        if (scan_table(data->GetArrowTable())) return true;
        reason = "could not read Arrow overlap columns";
        return false;
    }
    if (auto data = GraphParquetDataset(dataset)) {
        if (too_many(data->GetNumRows())) return false;
        // RowGroupColumn takes a leaf index. A nested field can shift it
        // away from the logical field index, so keep name lookup there.
        const auto schema = data->GetSchema();
        const bool project_id = !id.empty() && schema &&
            std::none_of(schema->fields().begin(), schema->fields().end(),
                         [](const auto& field) { return field->type()->num_fields() != 0; });
        for (int i = 0; i < data->GetNumRowGroups() && !scan.match; ++i) {
            const bool read = project_id ? ScanIdentifiers(data->ReadRowGroupColumn(i, id), scan, building)
                                         : scan_table(data->ReadRowGroup(i));
            if (!read) {
                reason = "could not read Parquet row group for overlap scan";
                return false;
            }
        }
        return true;
    }
    reason = "dataset is not a registered Arrow/Parquet table";
    return false;
}
} // namespace

std::vector<std::string> ExactRowSignatureColumns(const std::shared_ptr<arrow::Schema>& schema,
                                                  const std::string& label_name,
                                                  const TrainingConfiguration& config) {
    std::vector<std::string> columns;
    for (const auto& field : RoleFeatureFields(schema, label_name, config)) columns.push_back(field->name());
    for (const auto& target : TrainingTargetColumns(config, label_name)) columns.push_back(target);
    return columns;
}

bool ValidateSuppliedRoleLeakage(
    const TrainingConfiguration& config,
    const cyxwiz::ResolvedDatasetRole& train_role,
    const cyxwiz::ResolvedDatasetRole& role,
    const char* role_name,
    LaunchBlock& launch_result,
    cyxwiz::PartitionLeakageStatus& status,
    std::string& status_reason,
    sample_trace::PairCheck& check) {
    using sample_trace::PairCheck;
    using sample_trace::kMaxExactRowScanRows;
    using sample_trace::kMaxIdentifierScanRows;
    status_reason.clear();
    if (!role.IsSupplied()) {
        status = cyxwiz::PartitionLeakageStatus::Passed;
        check.kind = PairCheck::Derived;
        status_reason = "derived from Training Dataset by partition policy";
        return true;
    }

    auto train_schema = FindGraphDatasetSchema(train_role.dataset_name);
    auto role_schema = FindGraphDatasetSchema(role.dataset_name);
    auto train_label = ResolveRoleLabelField(train_schema, train_role.label_column);
    auto role_label = ResolveRoleLabelField(role_schema, role.label_column);
    if (!train_schema || !role_schema || !train_label || !role_label) {
        status = cyxwiz::PartitionLeakageStatus::Unavailable;
        check.kind = PairCheck::NoSchema;
        status_reason = "schema or label metadata was unavailable";
        return true;
    }

    const std::string id_column = FindSharedStableIdentifierColumn(
        train_schema, role_schema, train_label->name(), role_label->name());
    std::vector<std::string> train_columns, role_columns;
    if (id_column.empty()) {
        const auto row_count = [](const std::string& name) -> int64_t {
            if (auto data = GraphArrowDataset(name)) return data->GetNumRows();
            if (auto data = GraphParquetDataset(name)) return data->GetNumRows();
            return 0;
        };
        const auto train_rows = row_count(train_role.dataset_name);
        const auto role_rows = row_count(role.dataset_name);
        if (train_rows > kMaxExactRowScanRows - role_rows) {
            spdlog::warn("Track70: skipped exact-row {} overlap check for '{}' ({} training, {} supplied rows)",
                         role_name, role.dataset_name, train_rows, role_rows);
            status = cyxwiz::PartitionLeakageStatus::Unavailable;
            check.kind = PairCheck::ExactLimit;
            status_reason = "no shared stable identifier and exact-row scan limit exceeded";
            return true;
        }
        train_columns = ExactRowSignatureColumns(train_schema, train_label->name(), config);
        role_columns = ExactRowSignatureColumns(role_schema, role_label->name(), config);
    }

    OverlapScan scan;
    const auto limit = id_column.empty() ? kMaxExactRowScanRows : kMaxIdentifierScanRows;
    if (!ScanDatasetKeys(train_role.dataset_name, id_column, train_columns, limit, scan, true, status_reason) ||
        !ScanDatasetKeys(role.dataset_name, id_column, role_columns, limit, scan, false, status_reason)) {
        check.kind = scan.limit_exceeded ? (id_column.empty() ? PairCheck::ExactLimit : PairCheck::IdentifierLimit)
                                         : PairCheck::Unreadable;
        spdlog::warn("Track70: skipped {} overlap check for '{}' against '{}': {}",
                     role_name, role.dataset_name, train_role.dataset_name, status_reason);
        status = cyxwiz::PartitionLeakageStatus::Unavailable;
        return true;
    }

    if (scan.match) {
        check.kind = id_column.empty() ? PairCheck::ExactHit : PairCheck::IdentifierHit;
        const std::string overlap = id_column.empty()
            ? "contains an exact row also present in Training Dataset '" + train_role.dataset_name + "'"
            : "overlaps Training Dataset '" + train_role.dataset_name + "' on identifier column '" +
                  id_column + "' with value " + *scan.match;
        SetBlockedStatus(launch_result, std::string(role_name) + " dataset leakage detected",
                         std::string(role_name) + " Dataset '" + role.dataset_name + "' " + overlap +
                             ". External " + role_name + " data must not duplicate Training rows.");
        status = cyxwiz::PartitionLeakageStatus::Failed;
        status_reason = id_column.empty() ? "an exact duplicate row overlaps Training Dataset"
                                          : "overlap detected on identifier column '" + id_column + "'";
        return false;
    }
    if (scan.missing_id) {
        check.kind = PairCheck::MissingId;
        status = cyxwiz::PartitionLeakageStatus::Unavailable;
        status_reason = "identifier column '" + id_column + "' contains null values";
        return true;
    }
    status = cyxwiz::PartitionLeakageStatus::Passed;
    check.kind = id_column.empty() ? PairCheck::ExactClear : PairCheck::IdentifierClear;
    status_reason = id_column.empty() ? "bounded exact-row comparison found no overlap"
                                      : "no overlap found on identifier column '" + id_column + "'";
    return true;
}

// `label_read`: a loss reads the label, so both tables hold it in one type.
bool ValidateSuppliedRoleSchema(
    const TrainingConfiguration& config,
    const cyxwiz::ResolvedDatasetRole& train_role,
    const cyxwiz::ResolvedDatasetRole& role,
    const char* role_name,
    bool label_read,
    LaunchBlock& launch_result) {
    if (!role.IsSupplied()) return true;

    auto train_schema = FindGraphDatasetSchema(train_role.dataset_name);
    if (!train_schema) {
        SetBlockedStatus(
            launch_result,
            "Training dataset schema unavailable",
            "Could not inspect schema for Training dataset '" +
                train_role.dataset_name +
                "' while validating supplied " + std::string(role_name) +
                " dataset '" + role.dataset_name + "'.");
        return false;
    }

    auto role_schema = FindGraphDatasetSchema(role.dataset_name);
    if (!role_schema) {
        SetBlockedStatus(
            launch_result,
            std::string(role_name) + " dataset schema unavailable",
            "Could not inspect schema for supplied " + std::string(role_name) +
                " dataset '" + role.dataset_name + "'. Apply its Data Input "
                "node as a tabular Arrow/Parquet source before training.");
        return false;
    }

    // A label a role names must be in its table; a run without a label (no
    // loss) compares the feature columns only.
    auto train_label = ResolveRoleLabelField(train_schema, train_role.label_column);
    if (!train_role.label_column.empty() && !train_label) {
        SetBlockedStatus(
            launch_result,
            "Training dataset label unavailable",
            "Training dataset '" + train_role.dataset_name +
                "' does not contain label column '" + train_role.label_column + "'.");
        return false;
    }

    auto role_label = ResolveRoleLabelField(role_schema, role.label_column);
    if (!role.label_column.empty() && !role_label) {
        SetBlockedStatus(
            launch_result,
            std::string(role_name) + " dataset label unavailable",
            "Supplied " + std::string(role_name) + " dataset '" +
                role.dataset_name + "' does not contain label column '" + role.label_column +
                "'. Pick its Label column on its Data Input.");
        return false;
    }
    const std::string train_label_name = train_label ? train_label->name() : std::string();
    const std::string role_label_name = role_label ? role_label->name() : std::string();

    if (label_read && train_label && role_label && !train_label->type()->Equals(role_label->type())) {
        SetBlockedStatus(
            launch_result,
            std::string(role_name) + " dataset label mismatch",
            std::string(role_name) + " Dataset label column '" +
                role_label->name() + "' in dataset '" + role.dataset_name +
                "' has type " + role_label->type()->ToString() +
                ", but Training Dataset label column '" + train_label->name() +
                "' has type " + train_label->type()->ToString() + ".");
        return false;
    }

    const size_t targets = RegressionTargetWidth(config);
    if ((train_label && targets > static_cast<size_t>(train_schema->num_fields())) ||
        (role_label && targets > static_cast<size_t>(role_schema->num_fields()))) {
        SetBlockedStatus(launch_result, std::string(role_name) + " dataset label mismatch",
                         "The number of regression targets exceeds the number of columns.");
        return false;
    }
    if (train_label && role_label) {
        const auto train_targets = TrainingTargetColumns(config, train_label_name);
        const auto role_targets = TrainingTargetColumns(config, role_label_name);
        for (size_t i = 1; i < train_targets.size(); ++i) {
            const auto original = train_schema->GetFieldByName(train_targets[i]);
            const auto supplied = role_schema->GetFieldByName(role_targets.at(i));
            if (!original || !supplied || !original->type()->Equals(supplied->type())) {
                SetBlockedStatus(launch_result, std::string(role_name) + " dataset label mismatch",
                                 "Check target columns '" + train_targets[i] + "' and '" + role_targets[i] +
                                     "'. Both must be present with matching types.");
                return false;
            }
        }
    }
    const auto train_features = RoleFeatureFields(train_schema, train_label_name, config);
    const auto role_features = RoleFeatureFields(role_schema, role_label_name, config);
    if (train_features.size() != role_features.size()) {
        SetBlockedStatus(
            launch_result,
            std::string(role_name) + " dataset schema mismatch",
            std::string(role_name) + " Dataset '" + role.dataset_name +
                "' has " + std::to_string(role_features.size()) +
                " numeric feature columns after applying column roles, but Training Dataset '" + train_role.dataset_name +
                "' has " + std::to_string(train_features.size()) + ".");
        return false;
    }

    for (size_t i = 0; i < train_features.size(); ++i) {
        const auto& train_field = train_features[i];
        const auto& role_field = role_features[i];
        if (train_field->name() != role_field->name()) {
            SetBlockedStatus(
                launch_result,
                std::string(role_name) + " dataset schema mismatch",
                std::string(role_name) + " Dataset schema mismatch at feature " +
                    std::to_string(i) + ": expected Training feature '" +
                    train_field->name() + "' from dataset '" +
                    train_role.dataset_name + "', found '" +
                    role_field->name() + "' in dataset '" + role.dataset_name +
                    "'.");
            return false;
        }
        if (!train_field->type()->Equals(role_field->type())) {
            SetBlockedStatus(
                launch_result,
                std::string(role_name) + " dataset schema mismatch",
                std::string(role_name) + " Dataset feature '" +
                    role_field->name() + "' in dataset '" + role.dataset_name +
                    "' has type " + role_field->type()->ToString() +
                    ", but Training Dataset feature '" +
                    train_field->name() + "' has type " +
                    train_field->type()->ToString() + ".");
            return false;
        }
    }

    return true;
}

bool ValidateSequenceLaunchColumns(
    const std::string& dataset_name,
    const cyxwiz::TrainingConfiguration& config, std::string& error_message);

void NameSuppliedRoleLabels(const std::vector<MLNode>& nodes, cyxwiz::ResolvedDatasetRoles& roles) {
    for (auto* role : {&roles.dev, &roles.test})
        if (role->IsSupplied()) role->label_column = FindGraphLabelColumn(nodes, role->dataset_name, role->source_node_id);
}

void ResolveSuppliedRoleInputs(cyxwiz::ResolvedDatasetRoles& roles) {
    std::vector<int8_t> parts;
    if (auto arrow_ds = GraphArrowDataset(roles.train.dataset_name)) {
        parts = cyxwiz::PartitionValues(arrow_ds->GetArrowTable());
    } else if (auto sparse_ds = GraphSparseDataset(roles.train.dataset_name)) {
        parts = sparse_ds->GetPartition();
    }
    const auto has = [&parts](int8_t part) { return std::find(parts.begin(), parts.end(), part) != parts.end(); };
    roles.dev.joined_to_training = roles.dev.IsSupplied() && has(1);
    roles.test.joined_to_training = roles.test.IsSupplied() && has(2);
    for (auto* role : {&roles.dev, &roles.test}) {
        if (role->IsSupplied() && role->label_column.empty()) role->label_column = roles.train.label_column;
        if (role->joined_to_training) {
            spdlog::info("Training reads the supplied {} rows from '{}': the steps before the Data Split "
                         "transformed them",
                         role == &roles.dev ? "Validation" : "Test", roles.train.dataset_name);
        }
    }
}

bool ValidateSuppliedRolePreflight(
    cyxwiz::ResolvedDatasetRoles& roles,
    const cyxwiz::TrainingConfiguration& config,
    LaunchBlock& launch_result) {
    // Prepared inputs can differ from the initial GUI preflight. Capture
    // only this pass, without re-reading any source for the debugger.
    using sample_trace::PairCheck;
    auto& pairs = roles.pair_audit;
    pairs = {};
    ResolveSuppliedRoleInputs(roles);
    // A model that learns its own input asks no table for a label.
    const bool label_read = config.target.origin != TargetOrigin::Input;
    for (auto* role : {&roles.dev, &roles.test})
        if (!label_read && role->IsSupplied() && !ResolveRoleLabelField(FindGraphDatasetSchema(role->dataset_name), role->label_column))
            role->label_column.clear();
    auto& manifest = roles.manifest;
    if (config.sequence_batch.enabled) {
        // Sequence inputs own token/tag/POS contracts, not numeric feature/label
        // columns. Keep this preflight allocation-light; the existing sequence
        // batcher validates typed IDs, frozen metadata and role overlap before
        // the training executor can perform any updates.
        if (!roles.dev.IsSupplied() && !roles.test.IsSupplied()) return true;
        for (const auto* role : {&roles.train, &roles.dev, &roles.test}) {
            if (role != &roles.train && !role->IsSupplied()) continue;
            std::string error;
            if (!ValidateSequenceLaunchColumns(role->dataset_name, config, error)) {
                SetBlockedStatus(launch_result, "Sequence dataset columns unavailable", error);
                return false;
            }
        }
        // Do not report tabular label/row checks as sequence compatibility proof.
        if (roles.dev.IsSupplied()) pairs.validation.kind = PairCheck::Sequence;
        if (roles.test.IsSupplied()) pairs.test.kind = PairCheck::Sequence;
        manifest.dev_compatibility = cyxwiz::PartitionCompatibility::Unknown;
        manifest.test_compatibility = cyxwiz::PartitionCompatibility::Unknown;
        manifest.dev_leakage = cyxwiz::PartitionLeakageStatus::NotChecked;
        manifest.test_leakage = cyxwiz::PartitionLeakageStatus::NotChecked;
        manifest.dev_status_reason = manifest.test_status_reason =
            "Sequence schema columns checked; full role validation is owned by sequence batch construction";
        return true;
    }
    // A joined role is in the Training table: the pipeline run gave it the
    // training input's columns; its rows are its own partition.
    const auto joined = [](const cyxwiz::DatasetSourceRef& role, cyxwiz::PartitionCompatibility& compatibility,
                           cyxwiz::PartitionLeakageStatus& leakage, std::string& reason) {
        if (!role.joined_to_training) return false;
        compatibility = cyxwiz::PartitionCompatibility::Compatible;
        leakage = cyxwiz::PartitionLeakageStatus::NotChecked;
        reason = "prepared with the training rows (the steps before the Data Split transformed them)";
        return true;
    };
    const bool dev_joined =
        joined(roles.dev, manifest.dev_compatibility, manifest.dev_leakage, manifest.dev_status_reason);
    const bool test_joined =
        joined(roles.test, manifest.test_compatibility, manifest.test_leakage, manifest.test_status_reason);
    if (dev_joined) pairs.validation.kind = PairCheck::Joined;
    if (test_joined) pairs.test.kind = PairCheck::Joined;
    if (!dev_joined) {
        if (!ValidateSuppliedRoleSchema(
                config, roles.train, roles.dev, "Dev", label_read, launch_result)) {
            manifest.dev_compatibility =
                cyxwiz::PartitionCompatibility::Incompatible;
            manifest.dev_status_reason = launch_result.error_message;
            return false;
        }
        manifest.dev_compatibility = cyxwiz::PartitionCompatibility::Compatible;
    }
    if (!test_joined) {
        if (!ValidateSuppliedRoleSchema(
                config, roles.train, roles.test, "Test", label_read, launch_result)) {
            manifest.test_compatibility =
                cyxwiz::PartitionCompatibility::Incompatible;
            manifest.test_status_reason = launch_result.error_message;
            return false;
        }
        manifest.test_compatibility = cyxwiz::PartitionCompatibility::Compatible;
    }
    if (!dev_joined && !ValidateSuppliedRoleLeakage(
            config, roles.train, roles.dev, "Dev", launch_result,
            manifest.dev_leakage, manifest.dev_status_reason, pairs.validation)) {
        return false;
    }
    return test_joined || ValidateSuppliedRoleLeakage(
        config, roles.train, roles.test, "Test", launch_result,
        manifest.test_leakage, manifest.test_status_reason, pairs.test);
}

bool ValidateSequenceLaunchColumns(
    const std::string& dataset_name,
    const cyxwiz::TrainingConfiguration& config,
    std::string& error_message) {
    if (!config.sequence_batch.enabled) {
        return true;
    }

    auto schema = FindGraphDatasetSchema(dataset_name);
    if (!schema) {
        error_message =
            "Sequence training could not inspect tabular schema for dataset '" +
            dataset_name + "'.";
        return false;
    }

    struct RequiredColumn {
        std::string role;
        std::string name;
    };

    std::vector<RequiredColumn> required = {
        {"token", DefaultSequenceColumn(config.sequence_batch.token_column,
                                         "tokens")},
    };
    if (!config.sequence_batch.create_causal_lm_targets) {
        required.push_back({"tag", DefaultSequenceColumn(
            config.sequence_batch.tag_column, "ner_tags")});
    }
    if (!config.sequence_batch.pos_column.empty()) {
        required.push_back({"POS", config.sequence_batch.pos_column});
    }
    if (config.has_data_split &&
        !config.sequence_batch.sentence_id_column.empty()) {
        required.push_back({"sentence id",
                            config.sequence_batch.sentence_id_column});
    }

    std::vector<std::string> missing;
    for (const auto& column : required) {
        if (schema->GetFieldIndex(column.name) < 0) {
            missing.push_back(column.role + " column '" + column.name + "'");
        }
    }

    if (missing.empty()) {
        return true;
    }

    error_message = "Sequence training is missing ";
    for (size_t i = 0; i < missing.size(); ++i) {
        if (i > 0) {
            error_message += (i + 1 == missing.size()) ? " and " : ", ";
        }
        error_message += missing[i];
    }
    error_message += " in dataset '" + dataset_name + "'.";
    return false;
}


}  // namespace cyxwiz
