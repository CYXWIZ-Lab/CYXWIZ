#include "graph_training_launcher.h"
#include "../core/dense_optimizer_node.h"
#include "../core/training_activity.h"
#include "graph_training_inputs.h"
#include "../core/user_folders.h"

#include "../core/graph_training_prep.h"

#include "../core/arrow_dataset.h"
#include "../core/async_task_manager.h"
#include "../core/column_role_exclusions.h"
#include "../core/data_registry.h"
#include "../core/held_training_input.h"
#include "../core/label_column_resolver.h"
#include "../core/missing_values.h"
#include "../core/parquet_backed_dataset.h"
#include "../core/prepared_data_cache.h"
#include "../core/pipeline_runtime_capabilities.h"
#include "../core/training_input_preparation.h"
#include "../core/profiler_trace.h"
#include "../core/run_pins.h"
#include "../core/sparse_feature_dataset.h"
#include "../core/process_memory_snapshot.h"
#include "../core/training_trace_collector.h"
#include <cyxwiz/error_codes.h>
#include "panels/training_plot_panel.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <sstream>
#include <unordered_set>
#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gui {

namespace {

const std::string kGraphTrainingPreparationTaskName = "Prepare graph training";

void SetBlockedStatus(GraphTrainingLaunchResult& result,
                      std::string title,
                      std::string detail);

void PostPlotPanelUpdate(
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    std::function<void(cyxwiz::TrainingPlotPanel&)> update) {
    if (!update) {
        return;
    }
    cyxwiz::AsyncTaskManager::Instance().PostToMainThread(
        [plot_panel, update = std::move(update)]() mutable {
            if (auto panel = plot_panel.lock()) {
                update(*panel);
            }
        });
}

void ReportMaterializationProgress(
    cyxwiz::LambdaTask& task,
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    const cyxwiz::PipelineOperatorProgress& event,
    float task_progress) {
    const auto& message = event.message.empty() ? event.stage : event.message;
    task.ReportProgress(task_progress, message);
    cyxwiz::TrainingTraceCollector::Instance().RecordTaskProgress(
        task.GetId(),
        task.GetName(),
        event.stage.empty() ? "Materializing" : event.stage,
        task_progress,
        message,
        event.status.empty() ? "running" : event.status,
        event.node_id,
        event.node_name,
        event.estimated_memory_bytes,
        event.processed_items,
        event.total_items,
        event.memory_risk_level,
        event.available_memory_bytes,
        event.safe_memory_budget_bytes,
        event.process_memory_detected,
        event.process_resident_memory_bytes,
        event.process_private_memory_bytes,
        event.process_resident_growth_bytes,
        event.process_private_memory_name,
        event.process_memory_source,
        task.TraceStart());
    PostPlotPanelUpdate(
        plot_panel,
        [event, task_progress](cyxwiz::TrainingPlotPanel& panel) {
            const auto& message = event.message.empty() ? event.stage : event.message;
            panel.SetPreparationState(true, message, task_progress);
            // A Word Embeddings node training while the model prepares: its
            // own run on the dashboard.
            if (!event.figures.empty() || !event.notes.empty()) {
                panel.RecordWordVectorFigures(event.Figures());
            } else if (event.node_id >= 0) {
                panel.RecordWordVectorProgress(event.node_id, event.progress, event.message);
            }
            panel.RecordMaterializationProgress(
                event.stage,
                message,
                task_progress,
                event.estimated_memory_bytes,
                event.processed_items,
                event.total_items,
                event.node_id,
                event.node_name,
                event.memory_risk_level,
                event.status,
                event.available_memory_bytes,
                event.safe_memory_budget_bytes,
                event.process_memory_detected,
                event.process_resident_memory_bytes,
                event.process_private_memory_bytes,
                event.process_resident_growth_bytes,
                event.process_private_memory_name,
                event.process_memory_source);
        });
}

bool DispatchTrainingOnMainThread(
    cyxwiz::LambdaTask& task,
    GraphTrainingDispatch dispatch,
    cyxwiz::TrainingConfiguration config,
    int epochs,
    int batch_size,
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    std::function<void(bool)> callback,
    std::string& error_message) {
    auto promise = std::make_shared<std::promise<bool>>();
    auto error = std::make_shared<std::string>();
    auto cancelled = std::make_shared<std::atomic_bool>(false);
    auto config_ptr =
        std::make_shared<cyxwiz::TrainingConfiguration>(std::move(config));
    auto future = promise->get_future();

    cyxwiz::AsyncTaskManager::Instance().PostToMainThread(
        [dispatch = std::move(dispatch),
         config_ptr,
         epochs,
         batch_size,
         plot_panel,
         callback = std::move(callback),
         promise,
         error,
         cancelled]() mutable {
            try {
                if (cancelled->load()) {
                    promise->set_value(false);
                    return;
                }
                const bool started = dispatch(
                    std::move(*config_ptr),
                    epochs,
                    batch_size,
                    plot_panel,
                    std::move(callback));
                promise->set_value(started);
            } catch (const std::exception& e) {
                *error = e.what();
                promise->set_value(false);
            } catch (...) {
                *error = "Unknown training dispatch failure.";
                promise->set_value(false);
            }
        });

    while (future.wait_for(std::chrono::milliseconds(25)) !=
           std::future_status::ready) {
        if (task.ShouldStop()) {
            cancelled->store(true);
            error_message = "Training launch cancelled before dispatch.";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    const bool started = future.get();
    if (!started && !error->empty()) {
        error_message = *error;
    }
    return started;
}

cyxwiz::MaterializationCacheConfig DefaultMaterializationCacheConfig(
    const std::filesystem::path& project_root = {}) {
    cyxwiz::MaterializationCacheConfig config;
    config.mode = cyxwiz::MaterializationCacheMode::Auto;
    // No project open: the user's no-project folder (empty: no cache, the
    // data is prepared again), never the working folder.
    config.cache_root = project_root.empty()
        ? cyxwiz::NoProjectRunDir("prepared")
        : project_root.lexically_normal();
    config.artifact_format = "parquet";
    // Keep the prepared-data cache bounded; least recently used entries go.
    config.max_total_bytes = 10ull * 1024ull * 1024ull * 1024ull;
    config.max_entries = 32;
    return config;
}

std::atomic_bool g_materialization_rebuild_requested{false};

// Tells the dashboard what the prepared-data cache holds now.
void ReportMaterializationCacheUsage(
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    const cyxwiz::MaterializationCacheConfig& cache_config) {
    if (cache_config.mode == cyxwiz::MaterializationCacheMode::Disabled) {
        return;
    }
    const auto usage = cyxwiz::MeasureMaterializationCache(cache_config);
    PostPlotPanelUpdate(
        plot_panel,
        [usage,
         directory = cyxwiz::MaterializationCacheDirectory(cache_config).string(),
         limit = cache_config.max_total_bytes](cyxwiz::TrainingPlotPanel& panel) {
            panel.SetMaterializationCacheInfo(
                directory, usage.entries, usage.total_bytes, limit, 0, 0, std::string{});
        });
}

std::string FindDatasetName(const std::vector<MLNode>& nodes) {
    return cyxwiz::FindGraphDatasetName(nodes);
}

std::string FindLabelColumn(
    const std::vector<MLNode>& nodes,
    const std::string& dataset_name,
    int data_source_node_id) {
    return cyxwiz::FindGraphLabelColumn(nodes, dataset_name, data_source_node_id);
}

void ApplyLegacyOptimizerLoopParams(
    const std::vector<MLNode>& nodes,
    const cyxwiz::TrainingConfiguration& config,
    int& epochs,
    int& batch_size) {
    for (const auto& node : nodes) {
        if (config.optimizer_node_id >= 0 && node.id != config.optimizer_node_id) {
            continue;
        }
        if (!cyxwiz::IsSupportedOptimizerNodeType(node.type)) {
            continue;
        }

        auto ep_it = node.parameters.find("epochs");
        if (ep_it != node.parameters.end() && !ep_it->second.empty()) {
            if (config.has_data_loader) {
                spdlog::warn("epochs is set on the optimizer node AND a "
                             "DataLoader node is present - using DataLoader's "
                             "value ({}). Remove epochs from the optimizer "
                             "node to clear this warning.", epochs);
            } else {
                spdlog::warn("epochs on the optimizer node is deprecated - "
                             "move it to a DataLoader node. Honoring legacy "
                             "value for now.");
                try { epochs = std::stoi(ep_it->second); } catch (...) {}
            }
        }

        auto bs_it = node.parameters.find("batch_size");
        if (bs_it != node.parameters.end() && !bs_it->second.empty()) {
            if (config.has_data_loader) {
                spdlog::warn("batch_size is set on the optimizer node AND a "
                             "DataLoader node is present - using DataLoader's "
                             "value ({}). Remove batch_size from the optimizer "
                             "node to clear this warning.", batch_size);
            } else {
                spdlog::warn("batch_size on the optimizer node is deprecated - "
                             "move it to a DataLoader node. Honoring legacy "
                             "value for now.");
                try { batch_size = std::stoi(bs_it->second); } catch (...) {}
            }
        }
        break;
    }
}

// Preparation lives in core/graph_training_prep (shared with Server Nodes);
// these keep the launcher's call sites. The registry argument is the one the
// catalog is installed over (DataRegistry).
void ReconcileRuntimeTabularFeatureWidth(
    cyxwiz::DataRegistry&, const std::string& dataset_name, const std::string& label_column,
    cyxwiz::TrainingConfiguration& config) {
    cyxwiz::ReconcileRuntimeTabularFeatureWidth(dataset_name, label_column, config);
}

std::shared_ptr<arrow::Schema> FindTabularSchema(cyxwiz::DataRegistry&, const std::string& dataset_name) {
    return cyxwiz::FindGraphDatasetSchema(dataset_name);
}

bool ValidateSuppliedRolePreflight(
    cyxwiz::DataRegistry&, cyxwiz::ResolvedDatasetRoles& roles, const cyxwiz::TrainingConfiguration& config,
    GraphTrainingLaunchResult& launch_result) {
    cyxwiz::LaunchBlock block;
    if (cyxwiz::ValidateSuppliedRolePreflight(roles, config, block)) return true;
    SetBlockedStatus(launch_result, block.title, block.detail);
    return false;
}

bool ValidateSequenceLaunchColumns(
    cyxwiz::DataRegistry&, const std::string& dataset_name, const cyxwiz::TrainingConfiguration& config,
    std::string& error_message) {
    return cyxwiz::ValidateSequenceLaunchColumns(dataset_name, config, error_message);
}

void SetBlockedStatus(GraphTrainingLaunchResult& result,
                      std::string title,
                      std::string detail) {
    result.status_title = std::move(title);
    result.status_detail = std::move(detail);
    result.error_message = result.status_detail.empty()
        ? result.status_title
        : result.status_detail;
}

// The missing cells training would refuse in a registered table (in memory:
// empty cells and NaN; on disk: the file's empty-cell counts, NaN is found
// as the batches are read).
std::optional<MissingValuesBlock> CountMissingTrainingValues(cyxwiz::DataRegistry& registry,
                                                             const std::string& dataset_name,
                                                             const std::vector<std::string>& labels,
                                                             const std::vector<std::string>& excluded) {
    MissingValuesBlock block;
    block.dataset_name = dataset_name;
    if (const auto memory = registry.GetArrowDataset(dataset_name)) {
        const auto table = memory->GetArrowTable();
        if (!table) return std::nullopt;
        block.columns = cyxwiz::CountMissingTrainingColumns(*table, labels, excluded);
        block.total_rows = table->num_rows();
    } else if (const auto disk = registry.GetParquetBackedDataset(dataset_name)) {
        const auto schema = disk->GetSchema();
        if (!schema) return std::nullopt;
        for (int i = 0; i < schema->num_fields(); ++i) {
            const auto& field = schema->field(i);
            const bool label = std::find(labels.begin(), labels.end(), field->name()) != labels.end();
            if (!label && (field->name().rfind("__", 0) == 0 || !cyxwiz::IsNumericBatchFeatureType(field->type()) ||
                           std::find(excluded.begin(), excluded.end(), field->name()) != excluded.end()))
                continue;
            const int64_t nulls = disk->NullCount(field->name());
            if (nulls <= 0) continue;
            cyxwiz::MissingColumn c;
            c.name = field->name();
            c.rows = nulls;
            c.label = label;
            c.text = cyxwiz::IsTextArrowType(field->type()->id());
            block.columns.push_back(std::move(c));
        }
        std::stable_partition(block.columns.begin(), block.columns.end(),
                              [](const cyxwiz::MissingColumn& c) { return !c.label; });
        block.total_rows = disk->GetNumRows();
    } else {
        return std::nullopt;
    }
    if (block.columns.empty()) return std::nullopt;
    return block;
}

// The inputs training would refuse for missing values (decision M-1): the
// table the batchers read (`train_table`, empty when it is made inside
// training) and each supplied Validation / Test table. Sequence and
// time-series tables are made inside training: their refusal comes at the
// first batch. Runs on the launch task's worker: it reads every number column
// of an in-memory table.
std::vector<MissingValuesBlock> FindMissingTrainingValues(cyxwiz::DataRegistry& registry,
                                                          const cyxwiz::TrainingConfiguration& config,
                                                          const std::vector<MLNode>& nodes,
                                                          const std::string& train_table,
                                                          const std::string& label_column) {
    std::vector<MissingValuesBlock> blocks;
    if (config.sequence_batch.enabled || config.is_time_series) return blocks;
    if (!train_table.empty()) {
        const std::string requested =
            !config.target.primary_column.empty() ? config.target.primary_column : label_column;
        // The label as training will read it. A label the table lacks is
        // refused where the run's label is resolved; here it counts no label.
        const std::string label = cyxwiz::ResolveRuntimeLabelColumn(train_table, requested, config, &nodes).column;
        std::vector<std::string> targets = cyxwiz::TrainingTargetColumns(config, label);
        std::vector<std::string> excluded = config.excluded_feature_columns;
        if (targets.empty() && !label.empty()) cyxwiz::KeepOutColumn(label, excluded);
        // Pins with names: only what the wired ones read.
        const auto schema = config.loader_pins.OfTable() ? cyxwiz::TabularDatasetSchema(train_table) : nullptr;
        if (schema) {
            excluded = cyxwiz::ColumnsNoPinReads(config, *schema, label);
            std::erase_if(targets, [&excluded](const std::string& name) {
                return std::find(excluded.begin(), excluded.end(), name) != excluded.end();
            });
        }
        if (auto block = CountMissingTrainingValues(registry, train_table, targets, excluded)) {
            block->role = "Train";
            block->source_node_id = config.data_source_node_id;
            blocks.push_back(std::move(*block));
        }
    }
    const auto supplied = [&](const cyxwiz::ResolvedDatasetRole& role, const char* name) {
        if (!role.IsSupplied() || role.joined_to_training) return;
        if (auto block = CountMissingTrainingValues(registry, role.dataset_name,
                                                    cyxwiz::TrainingTargetColumns(config, role.label_column),
                                                    config.excluded_feature_columns)) {
            block->role = name;
            block->supplied = true;
            block->source_node_id = role.source_node_id;
            blocks.push_back(std::move(*block));
        }
    };
    supplied(config.dataset_roles.dev, "Validation");
    supplied(config.dataset_roles.test, "Test");
    return blocks;
}

} // namespace

std::vector<cyxwiz::ValidationIssue> CheckGraphLaunchReadiness(
    const std::vector<MLNode>& nodes,
    const cyxwiz::TrainingConfiguration& config,
    cyxwiz::DataRegistry& registry,
    const cyxwiz::RequestedRouteTrainingReadiness* route,
    bool* device_only_blocker) {
    std::vector<cyxwiz::ValidationIssue> issues;
    const auto node_name = [&nodes](int node_id) {
        for (const auto& node : nodes) {
            if (node.id == node_id) return node.name;
        }
        return std::string();
    };

    // 1. Sequence columns on every loaded partition (train, dev, test).
    if (config.sequence_batch.enabled) {
        const bool training_table_is_prepared =
            config.training_data_needs_pipeline_run ||
            std::any_of(nodes.begin(), nodes.end(), [](const MLNode& node) {
                return cyxwiz::ResolvePipelineRuntimeSupport(node.type).materializer_arrow_table_supported;
            });
        struct Partition {
            const char* role;
            std::string dataset_name;
            int node_id;
        };
        const std::string train_name = !config.dataset_roles.train.dataset_name.empty()
            ? config.dataset_roles.train.dataset_name : config.dataset_name;
        const Partition partitions[] = {
            {"Training", train_name, config.dataset_roles.train.source_node_id},
            {"Validation", config.dataset_roles.dev.dataset_name, config.dataset_roles.dev.source_node_id},
            {"Test", config.dataset_roles.test.dataset_name, config.dataset_roles.test.source_node_id},
        };
        for (const auto& partition : partitions) {
            // Unloaded inputs are reported by the compiler ("click Apply");
            // only a loaded schema can be checked here.
            if (partition.dataset_name.empty() || !FindTabularSchema(registry, partition.dataset_name)) {
                continue;
            }
            // Steps before the Split make the training table (a Tokenizer's
            // windows): the raw source has no token column yet. The launch
            // checks the prepared table once the steps have run (as the raw
            // width check is skipped for them below).
            if (&partition == &partitions[0] && training_table_is_prepared) continue;
            std::string error;
            if (!ValidateSequenceLaunchColumns(registry, partition.dataset_name, config, error)) {
                issues.push_back({cyxwiz::IssueLevel::Error, partition.node_id,
                                  node_name(partition.node_id),
                                  std::string(partition.role) + " data: " + error,
                                  cyxwiz::errors::Training::InvalidTrainingSetup});
            }
        }
    }

    // 2. Device route qualification (only graphs that train a model).
    const auto device_issue = issues.size();
    if (!config.layers.empty() && route != nullptr) {
        const cyxwiz::RequestedRouteTrainingReadiness& preview = *route;
        if (preview.route_available && preview.route_unresolved) {
            // The saved device is gone or not told apart: choosing it again is the fix, not Verify
            const bool can_fall_back = !config.strict_execution && preview.cpu_recovery_qualified;
            issues.push_back({can_fall_back ? cyxwiz::IssueLevel::Warning : cyxwiz::IssueLevel::Error, -1, "",
                preview.message + (can_fall_back ? " Until then a run falls back to ArrayFire CPU."
                                                 : " Until then training cannot start."),
                cyxwiz::errors::Training::InvalidTrainingSetup});
        } else if (preview.route_available && !preview.authorized) {
            const std::string device = preview.route_name.empty()
                ? std::string("the selected device") : "'" + preview.route_name + "'";
            const bool can_fall_back =
                !config.strict_execution && preview.cpu_recovery_qualified;
            if (can_fall_back) {
                issues.push_back({cyxwiz::IssueLevel::Warning, -1, "",
                    "Training device " + device + " is not qualified for training (" +
                        preview.message + "). The run would fall back to ArrayFire CPU. "
                        "Open Preferences > Devices and choose Verify for this device.",
                    cyxwiz::errors::Training::InvalidTrainingSetup});
            } else {
                issues.push_back({cyxwiz::IssueLevel::Error, -1, "",
                    "Training device " + device + " is not qualified for training on this machine (" +
                        preview.message + "). Open Preferences > Devices and choose Verify for this device.",
                    cyxwiz::errors::Training::InvalidTrainingSetup});
            }
        } else if (preview.route_available && preview.authorized &&
                   preview.type != cyxwiz::DeviceType::CPU &&
                   !config.strict_execution && !preview.cpu_recovery_qualified) {
            const std::string device = preview.route_name.empty()
                ? std::string("the selected device") : "'" + preview.route_name + "'";
            issues.push_back({cyxwiz::IssueLevel::Info, -1, "",
                "CPU recovery is not verified on this machine. If " + device +
                    " fails its launch check, the run stops instead of falling back to ArrayFire CPU. "
                    "To enable recovery, open Preferences > Devices and choose Verify for the CPU.",
                cyxwiz::errors::Training::InvalidTrainingSetup});
        }
    }

    const bool refused_device = issues.size() > device_issue &&
        issues[device_issue].level == cyxwiz::IssueLevel::Error;

    // 3. Data Input row limits that training does not apply.
    for (const auto& node : nodes) {
        if (node.type != NodeType::DataInput) continue;
        const auto limit_it = node.parameters.find("max_rows");
        const auto name_it = node.parameters.find("dataset_name");
        if (limit_it == node.parameters.end() || name_it == node.parameters.end()) continue;
        long long limit = 0;
        try { limit = std::stoll(limit_it->second); } catch (...) { continue; }
        if (limit <= 0) continue;
        const auto dataset = registry.GetArrowDataset(name_it->second);
        const auto table = dataset ? dataset->GetArrowTable() : nullptr;
        if (table && table->num_rows() > limit) {
            issues.push_back({cyxwiz::IssueLevel::Warning, node.id, node.name,
                "max_rows=" + limit_it->second + " is not applied by training: the loaded dataset has " +
                    std::to_string(table->num_rows()) + " rows and training uses all of them.",
                cyxwiz::errors::Training::InvalidTrainingSetup});
        }
    }
    if (device_only_blocker) {
        *device_only_blocker = refused_device &&
            std::count_if(issues.begin(), issues.end(), [](const auto& i) {
                return i.level == cyxwiz::IssueLevel::Error;
            }) == 1;
    }
    return issues;
}

cyxwiz::MaterializationCacheConfig GraphMaterializationCacheConfig(
    const std::filesystem::path& project_root) {
    return DefaultMaterializationCacheConfig(project_root);
}

GraphMaterializationPreflightResult PreflightGraphMaterialization(
    const std::vector<MLNode>& nodes,
    const std::vector<NodeLink>& links,
    const cyxwiz::TrainingConfiguration& config,
    cyxwiz::DataRegistry& registry,
    cyxwiz::MaterializationMemoryContext memory_context,
    const std::filesystem::path& /*project_root*/) {
    GraphMaterializationPreflightResult result;
    result.checked = true;
    result.dataset_name = !config.dataset_name.empty()
        ? config.dataset_name
        : FindDatasetName(nodes);

    if (result.dataset_name.empty()) {
        result.blocked = true;
        result.status_title = "Materialization preflight blocked";
        result.status_detail =
            "No dataset is configured for the materialization memory check.";
        return result;
    }

    auto source_dataset = registry.GetArrowDataset(result.dataset_name);
    auto source_table = source_dataset ? source_dataset->GetArrowTable() : nullptr;
    if (!source_table) {
        result.status_title = "Materialization estimate unavailable";
        result.status_detail =
            "A truthful pre-start estimate is unavailable for dataset '" +
            result.dataset_name + "' (it is not an in-memory table). Runtime "
            "memory guards remain active.";
        return result;
    }

    // The first step's own estimator on the source table; nothing runs.
    const int feeder = cyxwiz::TrainingInputFeeder(nodes, links);
    auto estimate = cyxwiz::EstimateFirstStepMemory(nodes, links, feeder, source_table, std::move(memory_context));
    if (!estimate.error.empty()) {
        result.blocked = true;
        result.status_title = "Materialization preflight blocked";
        result.status_detail = estimate.error;
        return result;
    }
    if (!estimate.available) {
        result.status_title = "No materializing estimate required";
        result.status_detail =
            "The first data step publishes no memory estimate. Runtime "
            "guards remain active for the data steps.";
        return result;
    }

    result.estimate_available = true;
    result.evidence = std::move(estimate.evidence);
    result.blocked = result.evidence.memory_risk_level == "blocked" ||
                     result.evidence.status == "blocked";
    result.requires_confirmation =
        result.evidence.memory_risk_level == "warning" ||
        result.evidence.memory_risk_level == "risky";
    result.status_title = result.blocked
        ? "Materialization memory check blocked"
        : result.requires_confirmation
            ? "Materialization memory confirmation required"
            : "Materialization memory check passed";
    result.status_detail = result.evidence.message;
    result.status_detail +=
        "\n\nThis is the first truthful operator estimate. Downstream shapes "
        "that depend on materialized data remain unknown and are protected by "
        "the runtime guard.";
    return result;
}

GraphTrainingLaunchResult StartGraphTrainingFromCompiledConfig(
    const std::vector<MLNode>& nodes,
    const std::vector<NodeLink>& links,
    cyxwiz::TrainingConfiguration config,
    cyxwiz::DataRegistry& registry,
    std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
    std::function<void(bool)> node_editor_callback,
    GraphTrainingDispatch dispatch,
    std::optional<cyxwiz::PipelineOperatorProgress>
        materialization_preflight_evidence,
    std::filesystem::path project_root,
    std::string canvas_prepared_dataset,
    cyxwiz::PreparedDataKey prepared_data_key,
    std::function<void(std::vector<MissingValuesBlock>)> on_missing_values,
    std::function<void(bool started, const std::string& why)> on_launch_end) {

    GraphTrainingLaunchResult result;

    if (HasActiveGraphTrainingPreparation()) {
        SetBlockedStatus(
            result,
            "Training preparation already active",
            "Wait for the current graph preparation to finish or cancel it "
            "before starting another training run.");
        return result;
    }

    if (!config.is_valid) {
        SetBlockedStatus(result,
                         "Training configuration blocked",
                         "Compiled training configuration is invalid.");
        return result;
    }
    if (!dispatch) {
        SetBlockedStatus(result,
                         "Training launch unavailable",
                         "Training dispatch callback is missing.");
        return result;
    }

    std::string dataset_name = !config.dataset_name.empty()
        ? config.dataset_name
        : FindDatasetName(nodes);
    if (dataset_name.empty()) {
        SetBlockedStatus(
            result,
            "Dataset not configured",
            "No dataset loaded. Please configure the Data Input node first.");
        spdlog::error(result.error_message);
        return result;
    }

    // The compiled label (the Data Split's Label column, else the Data
    // Input's). Steps before the Split may make it: then it is resolved on
    // their result, not on the source (TOFIX178 S0-e).
    std::string label_column = !config.dataset_roles.train.label_column.empty()
        ? config.dataset_roles.train.label_column
        : FindLabelColumn(nodes, dataset_name, config.data_source_node_id);
    if (!config.training_data_needs_pipeline_run) {
        // A label the loaded table lacks stops the launch, naming it: no
        // other column stands in for it.
        auto runtime_label = cyxwiz::ResolveRuntimeLabelColumn(dataset_name, label_column, config, &nodes);
        if (!runtime_label.error.empty()) {
            SetBlockedStatus(result, "Label column not found", runtime_label.error);
            spdlog::error(result.error_message);
            return result;
        }
        label_column = std::move(runtime_label.column);
        cyxwiz::ReconcileRuntimeDatasetTarget(config, label_column, dataset_name);
    }
    // With preprocessing nodes the input width is known only after the data
    // is prepared (reconciled again then), so skip the raw-schema width.
    if (!config.training_data_needs_pipeline_run &&
        std::none_of(nodes.begin(), nodes.end(), [](const MLNode& node) {
            return cyxwiz::ResolvePipelineRuntimeSupport(node.type).materializer_arrow_table_supported;
        })) {
        ReconcileRuntimeTabularFeatureWidth(
            registry, dataset_name, label_column, config);
    }
    if (config.dataset_roles.train.dataset_name.empty()) {
        config.dataset_roles.train.dataset_name = dataset_name;
    }
    config.dataset_roles.train.label_column = label_column;
    if (config.dataset_roles.dev.IsSupplied()) {
        config.dataset_roles.dev.label_column = FindLabelColumn(
            nodes, config.dataset_roles.dev.dataset_name,
            config.dataset_roles.dev.source_node_id);
    }
    if (config.dataset_roles.test.IsSupplied()) {
        config.dataset_roles.test.label_column = FindLabelColumn(
            nodes, config.dataset_roles.test.dataset_name,
            config.dataset_roles.test.source_node_id);
    }

    auto validate_supplied_role = [&registry](const cyxwiz::ResolvedDatasetRole& role,
                                              const char* role_name,
                                              GraphTrainingLaunchResult& launch_result) {
        if (!role.IsSupplied()) return true;
        if (registry.GetArrowDataset(role.dataset_name) ||
            registry.GetParquetBackedDataset(role.dataset_name) ||
            registry.GetSparseFeatureDataset(role.dataset_name)) {
            return true;
        }
        SetBlockedStatus(launch_result,
                         std::string(role_name) + " dataset unavailable",
                         "The supplied " + std::string(role_name) +
                             " dataset '" + role.dataset_name +
                             "' is not registered. Apply its Data Input node first.");
        return false;
    };
    if (!validate_supplied_role(config.dataset_roles.dev, "Dev", result) ||
        !validate_supplied_role(config.dataset_roles.test, "Test", result)) {
        return result;
    }
    if (!ValidateSuppliedRolePreflight(registry, config.dataset_roles, config, result)) {
        return result;
    }

    if (config.sequence_batch.enabled) {
        const bool has_arrow = registry.GetArrowDataset(dataset_name) != nullptr;
        const bool has_parquet = registry.GetParquetBackedDataset(dataset_name) != nullptr;
        if (!has_arrow && !has_parquet) {
            SetBlockedStatus(
                result,
                "Sequence dataset unavailable",
                "Sequence training requires a registered Arrow or Parquet "
                "table. Apply the Data Input node before training.");
            spdlog::error("StartTrainingFromGraph: {}", result.error_message);
            return result;
        }
    }

    int batch_size = config.batch_size;
    int epochs = config.epochs;
    ApplyLegacyOptimizerLoopParams(nodes, config, epochs, batch_size);

    result.started = true;
    result.status_title = "Training launch queued";
    result.status_detail =
        "Preparing graph materialization and training loaders in the background.";
    result.effective_dataset_name = dataset_name;
    result.label_column = label_column;
    result.epochs = epochs;
    result.batch_size = batch_size;

    auto steps = detail::CaptureTrainingSteps(nodes, label_column, config.target.primary_column);
    // What the training table is made from as this start begins
    // (held_training_input.h), taken with the steps' snapshot.
    auto run_start = cyxwiz::TrainingInputRunStartOf(nodes, links);
    auto materialization_cache_config =
        DefaultMaterializationCacheConfig(project_root);
    // Taken for this run; given back when the check below refuses it.
    const bool rebuild_requested = g_materialization_rebuild_requested.exchange(false);
    if (rebuild_requested) {
        materialization_cache_config.mode =
            cyxwiz::MaterializationCacheMode::Rebuild;
        spdlog::info("Graph materialization cache: rebuild requested for this run");
    }
    result.materialization_cache_enabled =
        materialization_cache_config.mode != cyxwiz::MaterializationCacheMode::Disabled;
    result.materialization_cache_mode = materialization_cache_config.mode;
    result.materialization_cache_root =
        materialization_cache_config.cache_root.string();
    spdlog::info(
        "Graph materialization cache: mode={}, root='{}', owner={}",
        cyxwiz::MaterializationCacheModeName(
            materialization_cache_config.mode),
        result.materialization_cache_root,
        project_root.empty() ? "standalone_runtime" : "active_project");

    // The canvas is held from here (the launch task reads its snapshot); the
    // Dashboard is cleared once the check finds nothing missing, and until
    // then keeps the last run.
    auto preparation_node_editor_callback = node_editor_callback;
    if (preparation_node_editor_callback) {
        preparation_node_editor_callback(true);
    }

    // Set once the dispatch took the run: the completion's success also
    // covers a launch that stopped at missing values.
    auto launched = std::make_shared<std::atomic_bool>(false);
    auto launch_task = std::make_shared<cyxwiz::LambdaTask>(
        kGraphTrainingPreparationTaskName,
        [launched,
         steps = std::move(steps),
         run_start = std::move(run_start),
         config = std::move(config),
         &registry,
         dataset_name = std::move(dataset_name),
         label_column = std::move(label_column),
         epochs,
         batch_size,
         cache_config = std::move(materialization_cache_config),
         rebuild_requested,
         materialization_preflight_evidence =
             std::move(materialization_preflight_evidence),
         plot_panel,
         callback = std::move(node_editor_callback),
         dispatch = std::move(dispatch),
         canvas_dataset = std::move(canvas_prepared_dataset),
         prepared_key = std::move(prepared_data_key),
         on_missing_values = std::move(on_missing_values)](cyxwiz::LambdaTask& task) mutable {
            CYXWIZ_PROFILE_ZONE("CyxWiz Prepare Graph Training");
            cyxwiz::TrainingActivity activity;
            if (!activity) throw std::runtime_error("An RL run or memory estimate is active. Try again when it finishes.");
            task.ReportProgress(0.01f, "Checking the data for missing values...");

            // The canvas run's table (TOFIX178 S0-d), while it is loaded: the
            // data steps already ran on it, nothing is prepared again. Without
            // one, the same table kept on disk by an earlier session (S0-e2).
            const auto loaded = [&registry](const std::string& name) {
                return !name.empty() && (registry.GetArrowDataset(name) || registry.GetParquetBackedDataset(name) ||
                                         registry.IsSparseFeatureDataset(name));
            };
            std::string prepared_dataset = canvas_dataset;
            std::string prepared_origin = "Prepared by the canvas run";
            bool loaded_here = false;  // registered by this task, so released by it when the run does not start
            if (!loaded(prepared_dataset) && cyxwiz::ProbePreparedData(cache_config, prepared_key)) {
                const std::string name = "prepared_" + prepared_key.key.substr(0, 16);
                if (loaded(name)) {
                    // The same prepared data, already loaded by another user of
                    // the cache (a Plot lane, Run Test, the debugger): shared.
                    prepared_dataset = name;
                    prepared_origin = "Loaded from the prepared data cache";
                    spdlog::info("StartTrainingFromGraph: training reads '{}', already loaded from the prepared "
                                 "data cache; the data steps do not run", name);
                } else {
                    task.ReportProgress(0.02f, "Loading the prepared data from disk...");
                    std::string error;
                    if (const auto registered =
                            cyxwiz::LoadPreparedData(cache_config, prepared_key, registry, name, &error)) {
                        prepared_dataset = *registered;
                        prepared_origin = "Loaded from the prepared data cache";
                        loaded_here = true;
                        spdlog::info("StartTrainingFromGraph: training reads '{}', prepared in an earlier session; "
                                     "the data steps do not run", *registered);
                    } else {
                        spdlog::warn("StartTrainingFromGraph: the prepared data on disk could not be used ({}); "
                                     "preparing it again", error);
                    }
                }
            }
            const bool use_canvas = loaded(prepared_dataset);
            // The run does not start: release what this task loaded and give
            // back a rebuild request, which belongs to the next Train.
            const auto not_started = [&] {
                if (loaded_here) registry.UnregisterTabularDataset(prepared_dataset);
                if (rebuild_requested) g_materialization_rebuild_requested.store(true);
            };

            // Missing values training would refuse, found before the run so the
            // report offers the fix: on the table the batchers read (the canvas
            // run's or the kept result, or the source when no step runs first).
            // Here, off the UI thread: it reads every number column.
            {
                const std::string train_table = use_canvas ? prepared_dataset
                                                : !config.training_data_needs_pipeline_run ? dataset_name
                                                                                            : std::string();
                auto blocks = FindMissingTrainingValues(registry, config, steps.label_steps, train_table, label_column);
                if (task.ShouldStop()) {
                    not_started();
                    return;
                }
                if (!blocks.empty()) {
                    size_t columns = 0;
                    for (const auto& block : blocks) columns += block.columns.size();
                    const std::string detail = std::to_string(columns) +
                                               (columns == 1 ? " column has" : " columns have") +
                                               " empty cells or NaN, which training does not use.";
                    spdlog::warn("StartTrainingFromGraph: not started: {}", detail);
                    // A table loaded from disk for this run is not kept (the
                    // fix changes the steps, so its key); the report reads only
                    // the counts.
                    not_started();
                    if (!on_missing_values) {
                        // No one to show the report: a failed task, whose
                        // completion releases the canvas.
                        task.MarkFailed("Not started: " + detail);
                        return;
                    }
                    cyxwiz::AsyncTaskManager::Instance().PostToMainThread(
                        [on_missing_values = std::move(on_missing_values), blocks = std::move(blocks)]() mutable {
                            on_missing_values(std::move(blocks));
                        });
                    task.MarkCompleted("Not started: " + detail, "not_started");
                    return;
                }
            }
            PostPlotPanelUpdate(plot_panel, [](cyxwiz::TrainingPlotPanel& panel) {
                panel.Clear();
                panel.SetPreparationState(true, "Preparing graph materialization and training loaders...", 0.02f);
                panel.SetVisible(true);
            });
            const auto now = std::chrono::system_clock::now().time_since_epoch();
            const auto run_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
            task.BeginTrainingTrace("train-" + std::to_string(run_ms));
            cyxwiz::TrainingTraceEvent setup;
            setup.task_id = task.GetId();
            setup.task_name = task.GetName();
            setup.task_stage = setup.stage = "TrainingSetup";
            setup.metric_scope = "task";
            setup.training_task = true;
            setup.status = "running";
            setup.message = "Preparing graph materialization and training loaders...";
            cyxwiz::TrainingTraceCollector::Instance().RecordTaskEvent(std::move(setup), task.TraceStart());
            if (materialization_preflight_evidence) {
                ReportMaterializationProgress(
                    task,
                    plot_panel,
                    *materialization_preflight_evidence,
                    0.04f);
            }
            task.ReportProgress(0.05f, "Preparing graph training launch...");
            PostPlotPanelUpdate(
                plot_panel,
                [](cyxwiz::TrainingPlotPanel& panel) {
                    panel.SetPreparationState(
                        true, "Preparing graph training launch...", 0.05f);
                });
            if (task.ShouldStop()) {
                return;
            }

            // The prepared table may predate BeginTrainingTrace. Record the
            // observed handoff, never assign the cost of an earlier run to this one.
            cyxwiz::TrainingTraceEvent preparation;
            preparation.task_id = task.GetId();
            preparation.task_name = task.GetName();
            preparation.metric_scope = "materialization";
            preparation.training_task = true;
            preparation.stage = preparation.task_stage =
                use_canvas ? (prepared_dataset == canvas_dataset ? "Canvas output" : "Cache hit") : "Direct input";
            preparation.message = use_canvas ? prepared_origin : "Training reads the loaded dataset.";
            preparation.status = "completed";
            preparation.task_progress = 1.0f;
            cyxwiz::TrainingTraceCollector::Instance().RecordTaskEvent(std::move(preparation), task.TraceStart());

            std::string effective_dataset_name = dataset_name;
            std::string effective_label_column = label_column;

            if (use_canvas) {
                if (prepared_dataset == canvas_dataset) {
                    spdlog::info("StartTrainingFromGraph: training reads '{}', prepared by the canvas run; "
                                 "the data steps do not run again", canvas_dataset);
                    // Kept for the next session, once per prepared table (in
                    // memory, sparse or on disk).
                    if (prepared_key.cacheable && !cyxwiz::ProbePreparedData(cache_config, prepared_key)) {
                        task.ReportProgress(0.5f, "Keeping the prepared data for the next session...");
                        std::string error;
                        const bool kept = cyxwiz::SavePreparedResult(cache_config, prepared_key, registry,
                                                                     canvas_dataset, &error);
                        if (kept) {
                            spdlog::info("StartTrainingFromGraph: '{}' is kept on disk for the next session",
                                         canvas_dataset);
                        } else {
                            spdlog::debug("StartTrainingFromGraph: '{}' not kept on disk: {}", canvas_dataset, error);
                        }
                    } else if (!prepared_key.cacheable && !prepared_key.reason.empty()) {
                        spdlog::debug("StartTrainingFromGraph: '{}' not kept on disk: {}", canvas_dataset,
                                      prepared_key.reason);
                    }
                }
                ReportMaterializationCacheUsage(plot_panel, cache_config);
                task.ReportProgress(0.65f, "Using the prepared data...");
                PostPlotPanelUpdate(
                    plot_panel,
                    [prepared_dataset, prepared_origin](cyxwiz::TrainingPlotPanel& panel) {
                        panel.SetMaterializationComplete(prepared_dataset, 0, prepared_origin);
                    });
                effective_dataset_name = prepared_dataset;
                // The training table this start loaded from the prepared data
                // cache, while it is current, for Compile's look at its columns
                // (held_training_input.h); the canvas run kept its own.
                if (prepared_dataset != canvas_dataset) cyxwiz::KeepTrainingInputTable(run_start, prepared_dataset);
                // The label on the data the steps before the Data Split made
                // (TOFIX178 S0-e): the column the graph names, or the one a
                // step declares it wrote the label to. Missing from the
                // result, training stops with its columns.
                auto runtime_label = cyxwiz::ResolveRuntimeLabelColumn(effective_dataset_name,
                                                                       effective_label_column, config, &steps.label_steps);
                if (!runtime_label.error.empty()) throw std::runtime_error(runtime_label.error);
                effective_label_column = std::move(runtime_label.column);
                cyxwiz::ReconcileRuntimeDatasetTarget(
                    config, effective_label_column, effective_dataset_name);
            } else {
                // Nothing for the pipeline run to prepare: a Data Input wired
                // straight to the Split, or a path it cannot make (images, read
                // by their own batchers). Training reads the source as it is.
                int table_steps = 0;
                for (const auto type : steps.types)
                    if (cyxwiz::ResolvePipelineRuntimeSupport(type).materializer_arrow_table_supported)
                        ++table_steps;
                if (table_steps > 0 && !prepared_key.reason.empty()) {
                    spdlog::warn("StartTrainingFromGraph: {} table step(s) not applied to '{}': {}", table_steps,
                                 effective_dataset_name, prepared_key.reason);
                    PostPlotPanelUpdate(
                        plot_panel,
                        [table_steps, reason = prepared_key.reason](cyxwiz::TrainingPlotPanel& panel) {
                            panel.SetMaterializationNotice(std::to_string(table_steps) +
                                                           " preprocessing node(s) were not applied: " + reason + ".");
                        });
                }
                PostPlotPanelUpdate(
                    plot_panel,
                    [effective_dataset_name](cyxwiz::TrainingPlotPanel& panel) {
                        panel.SetMaterializationComplete(effective_dataset_name, 0, "Read as loaded");
                    });
            }

            ReconcileRuntimeTabularFeatureWidth(
                registry, effective_dataset_name, effective_label_column,
                config);

            if (task.ShouldStop()) {
                return;
            }

            auto runtime_roles = config.dataset_roles;
            runtime_roles.train.dataset_name = effective_dataset_name;
            runtime_roles.train.label_column = effective_label_column;
            GraphTrainingLaunchResult role_validation;
            if (!ValidateSuppliedRolePreflight(registry, runtime_roles, config, role_validation)) {
                throw std::runtime_error(role_validation.error_message);
            }
            config.dataset_roles = runtime_roles;

            if (config.sequence_batch.enabled) {
                task.ReportProgress(0.75f, "Validating sequence launch columns...");
                PostPlotPanelUpdate(
                    plot_panel,
                    [](cyxwiz::TrainingPlotPanel& panel) {
                        panel.SetPreparationState(
                            true, "Validating sequence launch columns...", 0.75f);
                    });
                std::string sequence_column_error;
                if (!ValidateSequenceLaunchColumns(
                    registry, effective_dataset_name, config,
                        sequence_column_error)) {
                    throw std::runtime_error(sequence_column_error);
                }
            }

            config.dataset_name = effective_dataset_name;
            config.dataset_roles.train.dataset_name = effective_dataset_name;

            task.ReportProgress(0.9f, "Starting training...");
            PostPlotPanelUpdate(
                plot_panel,
                [](cyxwiz::TrainingPlotPanel& panel) {
                    panel.SetPreparationState(true, "Starting training...", 0.9f);
                });
            bool started = false;
            {
                CYXWIZ_PROFILE_ZONE("CyxWiz Dispatch Training");
                std::string dispatch_error;
                started = DispatchTrainingOnMainThread(
                    task,
                    std::move(dispatch),
                    std::move(config),
                    epochs,
                    batch_size,
                    plot_panel,
                    std::move(callback),
                    dispatch_error);
                if (!started && !dispatch_error.empty()) {
                    throw std::runtime_error(dispatch_error);
                }
            }

            if (!started) {
                throw std::runtime_error(
                    "Failed to start training. Another training session may be active "
                    "or the dataset could not be resolved.");
            }

            task.ReportProgress(1.0f, "Training started");
            launched->store(true);
            task.MarkCompleted("Training started", "started");
            PostPlotPanelUpdate(
                plot_panel,
                [](cyxwiz::TrainingPlotPanel& panel) {
                    panel.SetPreparationState(false);
                });
        });
    launch_task->SetCompletionCallback(
        [plot_panel, preparation_node_editor_callback, launched, on_launch_end = std::move(on_launch_end)](
            bool success,
            const std::string& error) {
            if (!success) {
                if (auto panel = plot_panel.lock()) {
                    panel->SetPreparationFailed(
                        error.empty() ? "Training preparation failed." : error);
                }
                if (preparation_node_editor_callback) {
                    preparation_node_editor_callback(false);
                }
            }
            if (!on_launch_end) return;
            if (launched->load()) {
                on_launch_end(true, std::string());
            } else if (success) {
                on_launch_end(false, std::string());  // stopped at missing values: on_missing_values said it
            } else {
                on_launch_end(false, error.empty() ? std::string("the training preparation was cancelled") : error);
            }
        });
    cyxwiz::AsyncTaskManager::Instance().Submit(launch_task);
    return result;
}

void RequestGraphMaterializationRebuild(bool requested) {
    g_materialization_rebuild_requested.store(requested);
}

bool IsGraphMaterializationRebuildRequested() {
    return g_materialization_rebuild_requested.load();
}

cyxwiz::MaterializationCacheUsage MeasureGraphMaterializationCache(
    const std::filesystem::path& project_root) {
    return cyxwiz::MeasureMaterializationCache(
        DefaultMaterializationCacheConfig(project_root));
}

cyxwiz::MaterializationCachePruneResult ClearGraphMaterializationCache(
    const std::filesystem::path& project_root) {
    if (HasActiveGraphTrainingPreparation()) {
        cyxwiz::MaterializationCachePruneResult refused;
        refused.error =
            "Training preparation is running; clear the cache after it finishes.";
        return refused;
    }
    const auto result = cyxwiz::ClearMaterializationCache(
        DefaultMaterializationCacheConfig(project_root));
    spdlog::info("Graph materialization cache cleared: {} entr{} removed ({} bytes)",
                 result.removed_entries,
                 result.removed_entries == 1 ? "y" : "ies",
                 result.freed_bytes);
    return result;
}

bool HasActiveGraphTrainingPreparation() {
    return cyxwiz::AsyncTaskManager::Instance().FindActiveTaskId(kGraphTrainingPreparationTaskName) != 0;
}

bool CancelGraphTrainingPreparation() {
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    const auto id = tasks.FindActiveTaskId(kGraphTrainingPreparationTaskName);
    return id != 0 && tasks.Cancel(id);
}

} // namespace gui
