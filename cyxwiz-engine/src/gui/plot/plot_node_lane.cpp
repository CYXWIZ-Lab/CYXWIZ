#include "plot_node_lane.h"

#include "../../core/arrow_dataset.h"
#include "../../core/async_task_manager.h"
#include "../../core/data_registry.h"
#include "../../core/fitted_state_link.h"
#include "../../core/graph_fingerprint.h"
#include "../../core/test_manager.h"
#include "../../core/test_predictions_table.h"
#include "../../core/training_manager.h"
#include "../../core/plot/neural_boundary_source.h"
#include "../../core/parquet_backed_dataset.h"
#include "../../core/pipeline_execution_task.h"
#include "../../core/pipeline_executor.h"
#include "../../core/training_input_preparation.h"
#include "../graph_training_launcher.h"
#include "../../core/node_executors/tree_model_artifact.h"
#include "../../core/plot/boundary_fitted_steps.h"
#include "../../core/plot/plot_tree_model.h"
#include "../../core/project_manager.h"

#include <arrow/api.h>

#include <imgui.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <sstream>

namespace cyxwiz::plot {

namespace {

// The steps that fit on the trainer's rows (TOFIX253 1.6): their saved
// values, and whether the grid can read real units through them.
void AddStepsBeforeModel(
    BoundarySource& boundary, const NodeResultPlan& plan, const PipelineExecutor& executor,
    const std::function<std::shared_ptr<arrow::Table>(int, int, std::string*, int64_t*)>& result_of) {
    if (plan.model_steps.empty()) return;
    const auto facts = executor.GetNodeRunFacts();
    std::vector<BoundaryStep> steps;
    std::string reason;
    bool saved = true;
    for (const auto& s : plan.model_steps) {
        BoundaryStep step{s.type, s.name, s.parameters, {}};
        if (const auto f = facts.find(s.id); f != facts.end()) step.state_path = f->second.fitted_state;
        saved = saved && !step.state_path.empty();
        if (reason.empty() && !StepKeepsRealUnits(s.type)) reason = s.name + " cannot be undone exactly";
        steps.push_back(std::move(step));
    }
    if (reason.empty() && !plan.model_steps_adjacent)
        reason = "Another step sits between " + steps.back().name + " and the model";
    if (reason.empty() && !saved) reason = "This run kept no fitted values of " + steps.front().name;
    const bool one_scaler = steps.size() == 1 && steps.front().type != gui::NodeType::FillMissingValues;
    boundary.before_model = BoundaryStepsWords(steps);
    boundary.steps_word = one_scaler ? "the scaler" : "the steps";
    if (!reason.empty()) {
        boundary.scaled_reason = reason;
        return;
    }
    boundary.fit_raw_rows = result_of(plan.model_raw_id, plan.model_raw_pin, nullptr, &boundary.fit_raw_rows_total);
    if (!boundary.fit_raw_rows) {
        boundary.scaled_reason = "The rows before " + steps.front().name + " were not kept";
        return;
    }
    // The test rows in real units: only when the predictor reads them through
    // Transform Only copies of the same steps (else they may be other rows,
    // or rows already scaled).
    if (plan.test_id >= 0) {
        if (plan.test_raw_id >= 0)
            boundary.test_raw_rows =
                result_of(plan.test_raw_id, plan.test_raw_pin, nullptr, &boundary.test_raw_rows_total);
        if (!boundary.test_raw_rows) {
            boundary.fit_raw_rows.reset();
            boundary.scaled_reason = plan.test_raw_id < 0
                                         ? plan.test_name + " does not read its rows through Transform Only copies of " +
                                               boundary.steps_word
                                         : "The test rows before " + boundary.steps_word + " were not kept";
            return;
        }
    }
    boundary.real_units = true;
    // The steps' values files stay while the plot can read them again (a
    // later run of the graph replaces them, fitted_state_link.h); the run's
    // executor held them from its end until here.
    std::vector<std::shared_ptr<void>> held;
    for (const auto& step : steps) held.push_back(HoldFittedStateFile(step.state_path));
    boundary.to_model = [steps, held](const std::vector<std::string>& features, const arrow::Table& raw_rows,
                                      std::string& error) -> BoundarySource::ToModel {
        auto runner = std::make_shared<BoundaryStepRunner>();
        if (!runner->Prepare(steps, features, raw_rows, error)) return {};
        return [runner](const BoundaryMatrix& rows, BoundaryMatrix& out, std::string& apply_error) {
            return runner->Apply(rows, out, apply_error);
        };
    };
}

// The table a plot reads (TOFIX154): a table in memory, or about this many
// rows from row groups spread over a table kept on disk, or an image
// folder's list of images (its index: file, class, size; built in the
// background after it loads, null until then); `rows` is the dataset's own
// count.
constexpr int64_t kPlotRowsFromDisk = 500000;
std::shared_ptr<arrow::Table> PlotTable(const std::string& name, int64_t& rows) {
    auto& registry = DataRegistry::Instance();
    if (registry.IsImageDataset(name)) {
        const auto index = registry.GetArrowDataset(DataRegistry::ImageIndexName(name));
        auto table = index ? index->GetArrowTable() : nullptr;
        rows = table ? table->num_rows() : 0;
        return table;
    }
    if (const auto memory = registry.GetArrowDataset(name)) {
        auto table = memory->GetArrowTable();
        rows = table ? table->num_rows() : 0;
        return table;
    }
    if (const auto disk = registry.GetParquetBackedDataset(name)) {
        rows = disk->GetNumRows();
        return disk->ReadSpreadRowGroups(kPlotRowsFromDisk);
    }
    rows = 0;
    return nullptr;
}

std::string ClockNow() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char buf[8];
    std::strftime(buf, sizeof(buf), "%H:%M", &tm);
    return buf;
}

// A loaded Data Input's table, as PlotTable reads it: in memory or kept on
// disk (a large file loads disk-backed; it read as "not read yet" and the
// plot loaded it again in a run of its own)
bool Loaded(const std::string& name) {
    const auto& registry = DataRegistry::Instance();
    return registry.IsArrowDataset(name) || registry.IsParquetBackedDataset(name) || registry.IsImageDataset(name);
}

// A fitted tree model's file as a table of its nodes (TOFIX134 P4.7): the
// Plot opens it as a Tree. Empty with `error` set when it cannot be read.
std::shared_ptr<arrow::Table> TreeModelTable(const std::string& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        *error = "The model file " + path + " cannot be opened.";
        return nullptr;
    }
    std::stringstream text;
    text << in.rdbuf();
    const TreeModelRows rows = ReadTreeModel(text.str());
    if (!rows.error.empty()) {
        *error = rows.error;
        return nullptr;
    }
    arrow::Int64Builder tree, trees;
    arrow::StringBuilder tree_name, node, parent, rule, cls;
    arrow::DoubleBuilder samples, value;
    bool ok = true;
    for (size_t i = 0; i < rows.node.size(); ++i) {
        ok = ok && tree.Append(rows.tree[i]).ok() && tree_name.Append(rows.tree_name[i]).ok() && node.Append(rows.node[i]).ok() &&
             parent.Append(rows.parent[i]).ok() && rule.Append(rows.rule[i]).ok() &&
             (std::isnan(rows.samples[i]) ? samples.AppendNull() : samples.Append(rows.samples[i])).ok() && cls.Append(rows.cls[i]).ok() &&
             (std::isnan(rows.value[i]) ? value.AppendNull() : value.Append(rows.value[i])).ok() && trees.Append(rows.trees).ok();
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(9);
    ok = ok && tree.Finish(&arrays[0]).ok() && tree_name.Finish(&arrays[1]).ok() && node.Finish(&arrays[2]).ok() &&
         parent.Finish(&arrays[3]).ok() && rule.Finish(&arrays[4]).ok() && samples.Finish(&arrays[5]).ok() && cls.Finish(&arrays[6]).ok() &&
         value.Finish(&arrays[7]).ok() && trees.Finish(&arrays[8]).ok();
    if (!ok) {
        *error = "The model's nodes could not be made into a table.";
        return nullptr;
    }
    std::vector<std::shared_ptr<arrow::Field>> fields;
    const auto& names = TreeModelColumns();
    for (size_t c = 0; c < names.size(); ++c) fields.push_back(arrow::field(names[c], arrays[c]->type()));
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

}  // namespace

const PlotNodeLane::Status& PlotNodeLane::StatusOf(int plot_id) { return entries_[plot_id].status; }

void PlotNodeLane::Forget(int plot_id) {
    Cancel(plot_id);
    if (const auto it = entries_.find(plot_id); it != entries_.end()) ReleaseModelTable(it->second.model_table, plot_id);
    entries_.erase(plot_id);
}

void PlotNodeLane::ReleaseModelTable(const std::string& name, int plot_id) {
    if (name.empty()) return;
    for (const auto& [id, entry] : entries_)
        if (id != plot_id && entry.model_table == name) return;
    DataRegistry::Instance().UnregisterTabularDataset(name);
}

PipelineExecutor& PlotNodeLane::Owned() {
    if (!owned_) owned_ = std::make_shared<PipelineExecutor>();
    return *owned_;
}

void PlotNodeLane::ReleaseNodes(const std::set<int>& node_ids) {
    if (owned_) owned_->ReleaseNodes(node_ids);
}

void PlotNodeLane::ReleaseAll() {
    if (owned_) owned_->ReleaseAll();
}

std::set<std::string> PlotNodeLane::OwnedNames() { return owned_ ? owned_->OwnedNames() : std::set<std::string>{}; }

void PlotNodeLane::Cancel(int plot_id) {
    auto it = entries_.find(plot_id);
    if (it == entries_.end() || it->second.task_id == 0) return;
    AsyncTaskManager::Instance().Cancel(it->second.task_id);
}

void PlotNodeLane::Plan(int plot_id, Entry& e, const std::vector<gui::MLNode>& nodes,
                        const std::vector<gui::NodeLink>& links) {
    e.plan = PlanNodeResult(plot_id, nodes, links, Loaded);
    Status& s = e.status;
    s.feeder_name = e.plan.feeder_name;
    s.feeder_id = e.plan.feeder_id;
    s.images = e.plan.state == NodeResultPlan::State::Images;
    s.images_gallery = s.images && e.plan.images_gallery;
    s.image_input_id = s.images ? e.plan.image_input_id : -1;
    s.image_input_name = s.images ? e.plan.image_input_name : std::string();
    s.needs_run = e.plan.state == NodeResultPlan::State::Run;
    s.run_node_count = e.plan.run_node_count;
    s.model = e.plan.model || e.plan.state == NodeResultPlan::State::TrainedModel;
    s.alternative_is_output = e.plan.alternative_is_output;
    if (e.plan.state != NodeResultPlan::State::TrainedModel) {
        s.network = Status::Network::None;
        s.network_changed = s.network_tested = false;
        e.drawn_serial = 0;
        e.drawn_test = nullptr;
    }
    if (s.state == Status::State::Running) return;  // finishes first
    // Nothing to show: the rows it read go (a deleted or unwired input's
    // table stayed held here).
    const auto drop_table = [&]() {
        if (!s.table && !s.sparse && s.dataset_name.empty()) return;
        s.table.reset();
        s.sparse = false;
        s.dataset_name.clear();
        s.source_rows = 0;
        e.result_fingerprint.clear();
        ++s.data_version;
    };
    switch (e.plan.state) {
        case NodeResultPlan::State::NotConnected:
            s.state = Status::State::NotConnected;
            drop_table();
            break;
        case NodeResultPlan::State::Unavailable:
            s.state = Status::State::Unavailable;
            drop_table();
            s.reason = e.plan.reason;
            s.alternative_id = e.plan.alternative_id;
            s.alternative_name = e.plan.alternative_name;
            break;
        case NodeResultPlan::State::Loaded:
            // Cheap: read again whenever the Data Input changed.
            if (!s.table || e.result_fingerprint != e.plan.fingerprint) ReadLoaded(e);
            break;
        case NodeResultPlan::State::Images:
            // The pictures are read by the Plot window; the lane holds the
            // images' list (File list) while they are loaded.
            if (!e.plan.images_loaded) {
                s.state = Status::State::Unavailable;
                drop_table();
                s.reason = e.plan.reason;
                s.alternative_id = -1;
                s.alternative_name.clear();
            } else if (!s.table || e.result_fingerprint != e.plan.fingerprint) {
                ReadLoaded(e);
            }
            break;
        case NodeResultPlan::State::TrainedModel:
            PlanNetwork(e, nodes, links);
            if (s.state == Status::State::Unavailable) drop_table();
            break;
        case NodeResultPlan::State::Run:
            if (!s.table && !s.sparse) {
                if (s.state != Status::State::Failed) s.state = Status::State::Idle;
            } else {
                s.state = e.result_fingerprint == e.plan.fingerprint ? Status::State::Ready : Status::State::OutOfDate;
            }
            break;
    }
}

void PlotNodeLane::PlanNetwork(Entry& e, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    Status& s = e.status;
    auto& training = TrainingManager::Instance();
    const auto active = training.GetActiveModelSnapshot();
    const std::shared_ptr<IExecutableModel>& model = active.model;
    const ActiveModelInfo& info = active.info;
    s.alternative_id = -1;
    s.alternative_name.clear();
    if (!model || !info.evaluation_config) {
        s.network = Status::Network::NotTrained;
        s.network_changed = s.network_tested = false;
        s.state = Status::State::Unavailable;
        s.reason = "Not trained yet: train the graph, and the decision boundary of " + e.plan.feeder_name +
                   " is drawn here.";
        s.boundary.reset();
        e.drawn_serial = 0;
        e.drawn_test = nullptr;
        return;
    }
    // A model made from another graph, or this one before an edit (D3).
    s.network_changed =
        info.graph_fingerprint.empty() || info.graph_fingerprint != ModelGraphFingerprint(nodes, links);
    // The last Run Test, when it was of this model.
    const auto predictions = DataRegistry::Instance().GetArrowDataset(kTestPredictionsDataset);
    std::shared_ptr<arrow::Table> tested = predictions ? predictions->GetArrowTable() : nullptr;
    if (tested && TestPredictionsModelSerial(*tested) != info.serial) tested.reset();
    s.network_tested = tested != nullptr;
    if (s.table && s.boundary && e.drawn_serial == info.serial && e.drawn_test == tested.get()) {
        s.network = Status::Network::Ready;
        s.state = Status::State::Ready;
        return;
    }
    // The rows it was trained on: the table the plot also shows.
    int64_t rows = 0;
    auto table = PlotTable(info.effective_dataset_name, rows);
    if (!table) {
        s.network = Status::Network::Ready;
        s.state = Status::State::Unavailable;
        s.reason = "The rows the model was trained on (" + info.effective_dataset_name +
                   ") are not loaded: open its Data Input and Apply, then Refresh.";
        s.boundary.reset();
        e.drawn_serial = 0;
        return;
    }
    TrainedBoundaryRequest request;
    request.model = model;
    request.trained = *info.evaluation_config;
    request.model_device = info.model_device;
    request.model_serial = info.serial;
    request.dataset = info.effective_dataset_name;
    request.label = info.effective_label_column;
    request.model_node = e.plan.feeder_name;
    request.test_predictions = tested;
    auto boundary = std::make_shared<BoundarySource>();
    boundary->model_node = e.plan.feeder_name;
    boundary->image_data = e.plan.image_data;
    for (const std::string& step : e.plan.trained_prepared_by)
        boundary->before_model += (boundary->before_model.empty() ? "" : ", then ") + step;
    // Train and Test are asked when the plot is drawn (the claim waits for them).
    boundary->trained = [request](const std::function<bool()>& stop) mutable {
        request.training_active = TrainingManager::Instance().IsTrainingActive();
        request.testing_active = TestManager::Instance().IsTestingActive();
        return LoadTrainedBoundary(request, stop);
    };
    if (tested) {
        // The confusion matrix and Open the test results read the test's table.
        boundary->test_rows = tested;
        boundary->test_rows_total = tested->num_rows();
        boundary->test_node = "Run Test";
        boundary->target_column = "true_class";
        boundary->test_prediction_column = "predicted_class";
        boundary->test_dataset = kTestPredictionsDataset;
    }
    s.boundary = std::move(boundary);
    s.table = table;
    s.source_rows = rows;
    s.dataset_name = info.effective_dataset_name;
    s.read_at = ClockNow();
    ++s.data_version;
    s.network = Status::Network::Ready;
    s.state = Status::State::Ready;
    s.error.clear();
    e.drawn_serial = info.serial;
    e.drawn_test = tested.get();
    e.result_fingerprint = e.plan.fingerprint;
}

void PlotNodeLane::ReadLoaded(Entry& e) {
    Status& s = e.status;
    int64_t rows = 0;
    auto table = PlotTable(e.plan.dataset_name, rows);
    if (!table) {
        s.state = Status::State::Idle;
        return;
    }
    s.table = table;
    s.source_rows = rows;
    s.dataset_name = e.plan.dataset_name;
    s.boundary.reset();
    s.read_at = ClockNow();
    ++s.data_version;
    s.state = Status::State::Ready;
    s.error.clear();
    e.result_fingerprint = e.plan.fingerprint;
}

void PlotNodeLane::Start(int plot_id, Entry& e, const std::shared_ptr<const void>& owner) {
    auto executor = std::make_shared<PipelineExecutor>();
    auto& pm = ProjectManager::Instance();
    executor->SetArtifactRoot(pm.GetArtifactsPath());
    executor->SetExportRoot(pm.GetExportsPath());
    executor->SetIngestionCacheRoot(pm.GetIngestionCachePath());
    executor->SetProjectRoot(pm.GetProjectRoot());
    // Finish takes the plot's own holds on the UI thread, after the run.
    executor->HoldFittedStatesAfterRun(true);
    const std::string name = "Plot data: " + (e.plan.feeder_name.empty() ? std::string("node") : e.plan.feeder_name);
    auto submission = SubmitPipelineExecutionTask(name, e.plan.pipeline_json, executor, owner);
    e.task_id = submission.task_id;
    e.executor = submission.executor;
    e.run_fingerprint = e.plan.fingerprint;
    e.status.state = Status::State::Running;
    e.status.progress = 0.0f;
    e.status.progress_text = "Starting";
    e.status.error.clear();
    spdlog::info("Plot node {}: running {} node(s) above it (task {})", plot_id, e.plan.run_node_count, e.task_id);
}

void PlotNodeLane::StartSparse(int plot_id, Entry& e, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                               const std::shared_ptr<const void>& owner) {
    (void)owner;
    // The steps above the vectorizer (the graph's own node and link types).
    std::vector<gui::MLNode> closure;
    for (const auto& n : nodes)
        if (std::find(e.plan.closure_ids.begin(), e.plan.closure_ids.end(), n.id) != e.plan.closure_ids.end()) closure.push_back(n);
    std::vector<gui::NodeLink> closure_links;
    for (const auto& l : links)
        if (std::find(e.plan.closure_ids.begin(), e.plan.closure_ids.end(), l.from_node) != e.plan.closure_ids.end() &&
            std::find(e.plan.closure_ids.begin(), e.plan.closure_ids.end(), l.to_node) != e.plan.closure_ids.end())
            closure_links.push_back(l);
    auto& pm = ProjectManager::Instance();
    auto result = std::make_shared<std::string>();
    Owned();
    const std::string name = "Sparse features: " + (e.plan.feeder_name.empty() ? std::string("node") : e.plan.feeder_name);
    auto task = std::make_shared<LambdaTask>(
        name, [plan = e.plan, closure = std::move(closure), closure_links = std::move(closure_links), result, owned = owned_,
               artifacts = pm.GetArtifactsPath(), exports = pm.GetExportsPath(), ingestion = pm.GetIngestionCachePath(),
               project = pm.GetProjectRoot(),
               // Training's prepared-data cache: the matrix is built once and read after
               // (by the Dashboard and by training) until the data or the vectorizer changes.
               cache = ::gui::GraphMaterializationCacheConfig(pm.GetProjectRoot())](LambdaTask& t) mutable {
            // The vectorizer's sparse features as training makes them: kept on
            // disk, else a run of the steps above it (TOFIX178 S0-f2); the run's
            // tables go with this lane's owner.
            for (auto& n : closure)
                if (n.id == plan.source_input_id && !plan.dataset_name.empty()) n.parameters["dataset_name"] = plan.dataset_name;
            const auto prepared = PrepareStepResult(
                closure, closure_links, plan.feeder_id, DataRegistry::Instance(), {project, artifacts, exports, ingestion},
                cache, [&t]() { return t.ShouldStop(); },
                [&t](float progress, const std::string& message) { t.ReportProgress(std::clamp(progress, 0.0f, 1.0f), message); },
                owned.get());
            if (t.ShouldStop() || prepared.cancelled) return;
            if (!prepared.ok) throw std::runtime_error(prepared.error.empty() ? std::string("The features could not be made.") : prepared.error);
            if (!DataRegistry::Instance().IsSparseFeatureDataset(prepared.dataset))
                throw std::runtime_error(plan.feeder_name + " gave no sparse features.");
            spdlog::info("Sparse features for the dashboard: {} ({})", prepared.dataset, prepared.from_disk ? "read from disk" : "built");
            *result = prepared.dataset;
            t.MarkCompleted("Sparse features ready");
        });
    e.task_id = AsyncTaskManager::Instance().Submit(task);
    e.executor.reset();
    e.sparse_result = result;
    e.run_fingerprint = e.plan.fingerprint;
    e.status.state = Status::State::Running;
    e.status.progress = 0.0f;
    e.status.progress_text = "Starting";
    e.status.error.clear();
    spdlog::info("Plot node {}: making sparse features with {} (task {})", plot_id, e.plan.feeder_name, e.task_id);
}

void PlotNodeLane::Finish(Entry& e) {
    auto task = AsyncTaskManager::Instance().GetTask(e.task_id);
    Status& s = e.status;
    if (task) {
        const TaskState state = task->GetState();
        if (state == TaskState::Pending || state == TaskState::Running) {
            s.progress = task->GetProgress();
            s.progress_text = task->GetStatusMessage();
            return;
        }
        if (state == TaskState::Failed) {
            s.state = Status::State::Failed;
            s.error = task->GetErrorMessage().empty() ? std::string("The run failed.") : task->GetErrorMessage();
        } else if (state == TaskState::Cancelled) {
            s.state = s.table || s.sparse ? Status::State::OutOfDate : Status::State::Idle;
        } else if (e.plan.sparse) {
            // Sparse features: no table; a Dashboard reads the matrix by name.
            if (e.sparse_result && !e.sparse_result->empty()) {
                s.table.reset();
                s.boundary.reset();
                s.sparse = true;
                s.dataset_name = *e.sparse_result;
                s.read_at = ClockNow();
                ++s.data_version;
                s.state = Status::State::Ready;
                e.result_fingerprint = e.run_fingerprint;
            } else {
                s.state = Status::State::Failed;
                s.error = e.plan.feeder_name + " gave no sparse features.";
            }
        } else if (e.plan.model) {
            // A trainer's Model pin: a tree model as the nodes of its trees (a
            // Tree plot), a classic model as the rows it was fitted on; either
            // way the model and its rows for a decision boundary (TOFIX134 S1).
            const auto& models = e.executor->ModelArtifacts();
            auto it = models.find(e.plan.feeder_id);
            const std::string path = it != models.end() ? it->second : std::string();
            // A node's table: its first output's (NodeResults), or a later
            // output's (NodePinResults: a split's Test rows).
            const auto& results = e.executor->NodeResults();
            const auto& pin_results = e.executor->NodePinResults();
            const auto result_of = [&results, &pin_results](int node_id, int pin, std::string* name,
                                                            int64_t* rows) -> std::shared_ptr<arrow::Table> {
                std::string result;
                if (pin >= 1) {
                    const auto r = pin_results.find({node_id, pin});
                    if (r == pin_results.end()) return nullptr;
                    result = r->second;
                } else {
                    const auto r = results.find(node_id);
                    if (r == results.end()) return nullptr;
                    result = r->second;
                }
                int64_t count = 0;
                auto table = PlotTable(result, count);
                if (name) *name = result;
                if (rows) *rows = count;
                return table;
            };
            std::string error = e.plan.feeder_name + " gave no model to plot.";
            std::shared_ptr<arrow::Table> table;
            std::string name;
            int64_t rows = 0;
            if (!path.empty() && !ReadTreeModelArtifactType(path).empty()) {
                table = TreeModelTable(path, &error);
                name = "ds_plot_model_" + std::to_string(e.plan.feeder_id);
                if (table && DataRegistry::Instance().RegisterArrowTable(table, name)) {
                    if (e.model_table != name) {
                        const std::string previous = e.model_table;
                        e.model_table = name;
                        ReleaseModelTable(previous, -1);  // another feeder's model, no longer shown here
                    }
                    rows = table->num_rows();
                } else {
                    table.reset();
                }
            } else if (!path.empty()) {
                table = result_of(e.plan.feeder_id, 0, &name, &rows);
                if (!table) error = e.plan.feeder_name + " gave no rows to plot.";
            }
            if (table) {
                auto boundary = std::make_shared<BoundarySource>();
                boundary->model_path = path;
                boundary->model_node = e.plan.feeder_name;
                boundary->target_column = e.plan.model_target;
                boundary->fit_rows = result_of(e.plan.feeder_id, 0, nullptr, &boundary->fit_rows_total);
                if (e.plan.test_id >= 0) {
                    boundary->test_rows =
                        result_of(e.plan.test_id, 0, &boundary->test_dataset, &boundary->test_rows_total);
                    boundary->test_node = e.plan.test_name;
                    boundary->test_prediction_column = e.plan.test_prediction;
                }
                boundary->image_data = e.plan.image_data;
                AddStepsBeforeModel(*boundary, e.plan, *e.executor, result_of);
                s.boundary = std::move(boundary);
                s.table = table;
                s.source_rows = rows;
                s.dataset_name = name;
                s.read_at = ClockNow();
                ++s.data_version;
                s.state = Status::State::Ready;
                e.result_fingerprint = e.run_fingerprint;
            } else {
                s.state = Status::State::Failed;
                s.error = error;
            }
        } else {
            // A link from a second output (Word Embeddings' Rows) reads that
            // pin's table, not the node's main result.
            std::string result_name;
            if (e.plan.feeder_pin > 0) {
                const auto& pins = e.executor->NodePinResults();
                const auto pin = pins.find({e.plan.feeder_id, e.plan.feeder_pin});
                if (pin != pins.end()) result_name = pin->second;
            } else {
                const auto& results = e.executor->NodeResults();
                const auto it = results.find(e.plan.feeder_id);
                if (it != results.end()) result_name = it->second;
            }
            int64_t rows = 0;
            auto table = result_name.empty() ? nullptr : PlotTable(result_name, rows);
            if (table) {
                s.boundary.reset();
                s.table = table;
                s.source_rows = rows;
                s.dataset_name = result_name;
                s.read_at = ClockNow();
                ++s.data_version;
                s.state = Status::State::Ready;
                e.result_fingerprint = e.run_fingerprint;
            } else {
                s.state = Status::State::Failed;
                s.error = e.plan.feeder_name + " gave no table to plot.";
            }
        }
    } else {
        s.state = s.table ? Status::State::OutOfDate : Status::State::Idle;
    }
    e.task_id = 0;
    // Its in-memory copies of disk inputs go now (the plot holds the rows it
    // read); its other names stay owned here until their nodes leave.
    if (e.executor) {
        e.executor->ReleaseAdmittedInputs();
        Owned().AdoptOwnership(*e.executor);
    }
    e.executor.reset();
    e.sparse_result.reset();
}

void PlotNodeLane::Poll(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                        const std::shared_ptr<const void>& owner) {
    (void)owner;
    for (auto& [id, e] : entries_)
        if (e.task_id != 0) Finish(e);
    const double now = ImGui::GetTime();
    if (last_plan_time_ >= 0 && now - last_plan_time_ < 0.5) return;
    last_plan_time_ = now;
    std::vector<int> alive;
    for (const auto& n : nodes) {
        if (n.type != gui::NodeType::Plot && n.type != gui::NodeType::Dashboard) continue;
        alive.push_back(n.id);
        Plan(n.id, entries_[n.id], nodes, links);
    }
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (std::find(alive.begin(), alive.end(), it->first) == alive.end() && it->second.task_id == 0) {
            ReleaseModelTable(it->second.model_table, it->first);
            it = entries_.erase(it);
        }
        else
            ++it;
    }
}

void PlotNodeLane::Refresh(int plot_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                           const std::shared_ptr<const void>& owner) {
    Entry& e = entries_[plot_id];
    if (e.task_id != 0) return;  // running already
    if (e.plan.state == NodeResultPlan::State::TrainedModel) e.drawn_serial = 0;  // draw again
    Plan(plot_id, e, nodes, links);
    if (e.plan.state == NodeResultPlan::State::Loaded ||
        (e.plan.state == NodeResultPlan::State::Images && e.plan.images_loaded))
        ReadLoaded(e);
    else if (e.plan.state == NodeResultPlan::State::Run) {
        // Its run covers part of the graph: the rest's State files stay.
        KeepNamedFittedStateFiles(nodes);
        if (e.plan.sparse) StartSparse(plot_id, e, nodes, links, owner);
        else Start(plot_id, e, owner);
    }
}

}  // namespace cyxwiz::plot
