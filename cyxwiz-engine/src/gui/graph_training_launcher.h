#pragma once

#include "../core/graph_compiler.h"
#include "../core/materialization_memory_types.h"
#include "../core/node_executors/pipeline_operator.h"
#include "../core/prepared_data_cache.h"
#include "../core/execution_device_preferences.h"
#include "../core/missing_columns.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {
class DataRegistry;
class TrainingPlotPanel;
} // namespace cyxwiz

namespace gui {

// An input training would refuse for missing values, found before the run
// (decision M-1 of the missing-values fix) by the launch task: the "Cannot
// start training" report offers the fix.
struct MissingValuesBlock {
    std::string role;          // "Train", "Validation", "Test"
    bool supplied = false;     // its own Data Input (a supplied Validation / Test)
    int source_node_id = -1;   // the Data Input it comes from
    std::string dataset_name;  // the table training reads
    std::vector<cyxwiz::MissingColumn> columns;
    int64_t total_rows = -1;
};

struct GraphTrainingLaunchResult {
    bool started = false;
    std::string status_title;
    std::string status_detail;
    std::string error_message;
    std::string effective_dataset_name;
    std::string label_column;
    bool materialization_cache_enabled = false;
    cyxwiz::MaterializationCacheMode materialization_cache_mode =
        cyxwiz::MaterializationCacheMode::Disabled;
    std::string materialization_cache_root;
    int epochs = 0;
    int batch_size = 0;
};

struct GraphMaterializationPreflightResult {
    bool checked = false;
    bool estimate_available = false;
    bool blocked = false;
    bool requires_confirmation = false;
    std::string dataset_name;
    std::string status_title;
    std::string status_detail;
    cyxwiz::PipelineOperatorProgress evidence;
};

// The dataset to train on and its label column are in the configuration
// (`config.dataset_name`, `config.dataset_roles.train.label_column`): the
// launcher writes both before it dispatches.
using GraphTrainingDispatch = std::function<bool(
    cyxwiz::TrainingConfiguration config,
    int epochs,
    int batch_size,
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    std::function<void(bool)> node_editor_callback)>;

// Shared cache policy for graph preprocessing used by Train and checkpoint
// evaluation preparation.
cyxwiz::MaterializationCacheConfig GraphMaterializationCacheConfig(
    const std::filesystem::path& project_root = {});

// Synchronous, allocation-light pre-start check. It executes the existing
// operator-owned estimator and stops at its first memory decision; it does not
// publish a dataset or approximate unknown downstream shapes.
// Train skips it when the prepared data is current or on disk.
GraphMaterializationPreflightResult PreflightGraphMaterialization(
    const std::vector<MLNode>& nodes,
    const std::vector<NodeLink>& links,
    const cyxwiz::TrainingConfiguration& config,
    cyxwiz::DataRegistry& registry,
    cyxwiz::MaterializationMemoryContext memory_context = {},
    const std::filesystem::path& project_root = {});

// Prepared-data cache actions (Training Dashboard).
// The next graph training rebuilds its prepared data instead of reusing it.
void RequestGraphMaterializationRebuild(bool requested = true);
bool IsGraphMaterializationRebuildRequested();
cyxwiz::MaterializationCacheUsage MeasureGraphMaterializationCache(
    const std::filesystem::path& project_root = {});
// Refuses (error set) while a training preparation is running.
cyxwiz::MaterializationCachePruneResult ClearGraphMaterializationCache(
    const std::filesystem::path& project_root = {});

// Launch-readiness findings Compile reports before a run is started, so Train
// never starts a task that is already known to fail:
//  - sequence token / sentence-id / tag columns missing from a loaded
//    train, dev or test dataset (the same check Train runs);
//  - the device saved in Preferences > Devices is not among this machine's
//    devices, or several match it (choose it again);
//  - the requested device route is not qualified for training on this machine
//    (error under the strict execution policy or when CPU recovery is not
//    qualified, otherwise a warning that the run moves to ArrayFire CPU);
//  - a Data Input max_rows limit that training does not apply.
// `route` is the device decision previewed by the caller (Compile uses
// PreviewRequestedRouteTrainingReadiness, the run preflight's own route
// resolution); null skips the device check. A sole device refusal can be
// retired after verification. Other findings can share its error code.
std::vector<cyxwiz::ValidationIssue> CheckGraphLaunchReadiness(
    const std::vector<MLNode>& nodes,
    const cyxwiz::TrainingConfiguration& config,
    cyxwiz::DataRegistry& registry,
    const cyxwiz::RequestedRouteTrainingReadiness* route = nullptr,
    bool* device_only_blocker = nullptr);

GraphTrainingLaunchResult StartGraphTrainingFromCompiledConfig(
    const std::vector<MLNode>& nodes,
    const std::vector<NodeLink>& links,
    cyxwiz::TrainingConfiguration config,
    cyxwiz::DataRegistry& registry,
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    std::function<void(bool)> node_editor_callback,
    GraphTrainingDispatch dispatch,
    std::optional<cyxwiz::PipelineOperatorProgress>
        materialization_preflight_evidence = std::nullopt,
    std::filesystem::path project_root = {},
    // The table the canvas runs already prepared for training (TOFIX178 S0-d);
    // empty prepares the data from the Data Input.
    std::string canvas_prepared_dataset = {},
    // The disk key of that table (TOFIX178 S0-e2): training loads it from the
    // prepared data cache when the canvas has none, and keeps a canvas table
    // there for the next session.
    cyxwiz::PreparedDataKey prepared_data_key = {},
    // The launch task first counts the empty cells and NaN training would
    // refuse (off the UI thread). When there are some, training does not
    // start: this runs on the main thread with them, and neither the
    // Dashboard nor `node_editor_callback(false)` is called. Without it the
    // task fails instead (its completion releases the canvas).
    std::function<void(std::vector<MissingValuesBlock>)> on_missing_values = {},
    // Once the queued launch has ended, on the main thread: started (the
    // dispatch took the run), or not and why ("" after `on_missing_values`
    // already said it). Not called when the launch is refused before it is
    // queued (the result says why).
    std::function<void(bool started, const std::string& why)> on_launch_end = {});

// True while a graph's training data is being prepared (before the run
// starts).
bool HasActiveGraphTrainingPreparation();

// Cancels the graph training preparation in progress (its data steps, a
// Word Embeddings node's training among them); false when none runs.
bool CancelGraphTrainingPreparation();

} // namespace gui
