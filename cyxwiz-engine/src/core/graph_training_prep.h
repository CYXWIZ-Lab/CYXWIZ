#pragma once

// Headless training preparation shared by every host (TOFIX118 P2); see
// graph_training_prep.cpp. Datasets come from the GraphDatasetCatalog.

#include "dataset_partitions.h"
#include "graph_compiler.h"
#include "graph_model.h"

#include <arrow/api.h>

#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// Why a launch was refused (same fields the Engine shows).
struct LaunchBlock {
    std::string title;
    std::string detail;
    std::string error_message;
};

// The first Data Input's dataset name, and the label column configured for a
// dataset (the data-source node wins, then the matching Data Input, then the
// first Data Input).
std::string FindGraphDatasetName(const std::vector<gui::MLNode>& nodes);
std::string FindGraphLabelColumn(const std::vector<gui::MLNode>& nodes, const std::string& dataset_name,
                                 int data_source_node_id);

// Schema of a catalog table the Arrow or Parquet batchers read, or null.
std::shared_ptr<arrow::Schema> TabularDatasetSchema(const std::string& dataset_name);
// Schema of a catalog dataset (Arrow, Parquet or sparse CSR), or null.
std::shared_ptr<arrow::Schema> FindGraphDatasetSchema(const std::string& dataset_name);

// The label column training reads from the loaded dataset `dataset_name`.
// It is the column the graph names (`requested_label`), or the one a step of
// the graph declares it writes the target to: a sparse feature set's own
// label, the column of a target the graph makes (the time-series window's
// `y`), or `y` when a step that takes the label as its `label_col` (Text
// Tokenizer, the vectorizers, the projection steps) wrote it out under that
// name (`nodes`: the graph, null when the caller has none). It is never
// another column picked by its name. When the table lacks the label:
// `error` says so, naming the column, if the run's loss needs it; with no
// loss on it the run reads no label (`column` empty). No requested label is
// no label.
struct RuntimeLabelColumn {
    std::string column;
    std::string error;
};
RuntimeLabelColumn ResolveRuntimeLabelColumn(const std::string& dataset_name, const std::string& requested_label,
                                             const TrainingConfiguration& config,
                                             const std::vector<gui::MLNode>* nodes);
// The target column reconciled to the run-time label, and the tabular input
// width reconciled to the run-time schema.
void ReconcileRuntimeDatasetTarget(TrainingConfiguration& config, const std::string& resolved_label,
                                   const std::string& dataset_name);
void ReconcileRuntimeTabularFeatureWidth(const std::string& dataset_name, const std::string& label_column,
                                         TrainingConfiguration& config);
// Points a freshly compiled `config` at the table a trained model read:
// `dataset_name`, and its label as that table names it (a Text Tokenizer
// writes the graph's label out as `y`), for the Train role and the target the
// batchers read. Run Test and a loaded checkpoint compile the graph again and
// need it. Returns why the label cannot be read, empty when it can.
std::string ReadTrainedTable(TrainingConfiguration& config, const std::string& dataset_name,
                             const std::string& label_column, const std::vector<gui::MLNode>& nodes);
// A table model's inputs by name, in training order: the numeric columns the
// Arrow or Parquet training batchers of `config` read from the loaded dataset
// (TrainingFeatureColumnNames); empty when the dataset is not loaded or has no
// such label, or when the model reads the pins of a Data Loader.
std::vector<std::string> TabularModelInputNames(const std::string& dataset_name, const std::string& label_column,
                                                const TrainingConfiguration& config);

// The Label column of each supplied Validation / Test input, as its own Data
// Input names it. Every run names them before the two below.
void NameSuppliedRoleLabels(const std::vector<gui::MLNode>& nodes, ResolvedDatasetRoles& roles);
// Train, Run Test and restart must agree on supplied labels and on which
// partitions were already joined to the training table by a pipeline.
void ResolveSuppliedRoleInputs(ResolvedDatasetRoles& roles);
// Check schema compatibility and leakage or the required sequence columns.
bool ValidateSuppliedRolePreflight(ResolvedDatasetRoles& roles, const TrainingConfiguration& config,
                                   LaunchBlock& launch_result);
bool ValidateSequenceLaunchColumns(const std::string& dataset_name, const TrainingConfiguration& config,
                                   std::string& error_message);

}  // namespace cyxwiz
