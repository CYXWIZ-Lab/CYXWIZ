// Data Studio: the graph read into the shell's model, and the routes in
// (ShowQuery, ShowProfile) and out (Show on canvas). Drawing is in
// data_studio_panel_render.cpp.

#include "data_studio_panel.h"

#include "image_gallery_view.h"
#include "sound_gallery_view.h"
#include "../node_type_import_registry.h"
#include "../../core/column_list.h"
#include "../../core/node_executors/hypothesis_test_operator.h"
#include "../../core/groups_presentation.h"
#include "../../core/stats_presentation.h"
#include "../separate_windows.h"

#include "../../core/data_studio_publish.h"
#include "../../core/preparation_recipe.h"
#include "../../core/subgraph_order.h"
#include "../../core/explore_presentation.h"
#include "../../core/guided_sql.h"
#include "../../core/dataset_catalog.h"
#include "../../core/sql_editing.h"
#include "../../core/dataset_picker_presentation.h"
#include "../../core/image_index_service.h"
#include "../../core/sound_index_service.h"
#include "../node_editor.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <set>
#include <unordered_map>

namespace cyxwiz {

DataStudioPanel::DataStudioPanel() {
    query_editor_ = std::make_unique<QueryEditor>();
    profile_ = std::make_unique<ProfileView>();
    profile_->on_missing = [this](const std::string& column) { ShowExplore(active_dataset_, ExploreTab::Missing, column); };
    profile_->on_outliers = [this](const std::string& column) { ShowExplore(active_dataset_, ExploreTab::Outliers, column); };
    profile_->on_distribution = [this](const std::string& column) { ShowExplore(active_dataset_, ExploreTab::Distribution, column); };
    profile_->on_correlation = [this] { ShowExplore(active_dataset_, ExploreTab::Correlation); };
    profile_->on_samples = [this](const std::string& check) {
        ShowExplore(active_dataset_, ExploreTab::Samples);
        samples_->ShowCheck(check);
    };
    profile_->on_fix = [this](const std::string& check, size_t count) {
        ShowPrepare(active_dataset_);
        prepare_->ProposeFor(check, count);
    };
    leave_out_.on_show = [this] { ShowPrepare(active_dataset_); };
    samples_ = std::make_unique<SamplesView>(leave_out_);
    auto images = std::make_unique<ImageGalleryView>();
    auto recordings = std::make_unique<SoundGalleryView>();
    images_ = images.get();
    recordings_ = recordings.get();
    samples_->Add(std::move(images));
    samples_->Add(std::move(recordings));
    samples_->on_open_index = [this](const std::string& index) { ShowExplore(index, ExploreTab::Query); };
    missing_ = std::make_unique<MissingView>();
    missing_->on_open_query = [this](const std::string& sql) { ShowQuery(active_dataset_, sql); };
    missing_->on_open_profile = [this](const std::string& column) { ShowExplore(active_dataset_, ExploreTab::Profile, column); };
    missing_->drop_blocker = [this]() -> std::string {
        if (!node_editor_) return "No graph is open";
        if (!NodeOfDataset(active_dataset_)) return "This data is not a table of this graph's nodes; pick a Data Input or a node result in the list";
        return "";
    };
    outliers_ = std::make_unique<OutliersView>();
    correlation_ = std::make_unique<CorrelationView>();
    distribution_ = std::make_unique<DistributionView>();
    tests_ = std::make_unique<TestsView>();
    regression_ = std::make_unique<RegressionView>();
    time_to_event_ = std::make_unique<TimeToEventView>();
    groups_ = std::make_unique<GroupsView>();
    projection_ = std::make_unique<ProjectionView>();
    plugins_ = std::make_unique<PluginsView>();
    series_ = std::make_unique<SeriesView>();
    forecast_ = std::make_unique<ForecastView>();
    signal_ = std::make_unique<SignalView>();
    text_ = std::make_unique<TextView>();
    projection_->groups_shown = [this](const std::string& dataset) { return groups_ ? groups_->Shown(dataset) : nullptr; };
    // Groups and projections go into the graph as their nodes (TOFIX129 D5): in the
    // data path (a step: the rest of the graph gets the new columns) or as a branch.
    const auto add_node = [this](::gui::NodeType type, const std::string& name, std::map<std::string, std::string> params,
                                 bool step) -> std::string {
        const studio::GraphNode* from = NodeOfDataset(active_dataset_);
        if (!from || !node_editor_) return "This data is not a table of this graph's nodes; pick a Data Input or a node result in the list.";
        if (step) node_editor_->RequestStepAfter(from->id, type, name, std::move(params));
        else node_editor_->RequestBranchAfter(from->id, type, std::move(params), name);
        return std::string("Added the node \"") + name + "\" " + (step ? "after" : "reading") + " \"" + from->name +
               "\" (Ctrl+Z on the canvas undoes it). " + (step ? explore_view::StepAddedNote() : explore_view::BranchAddedNote());
    };
    groups_->add_to_graph = [add_node](const groups::GroupsRequest& r, bool step) {
        ::gui::NodeType type = ::gui::NodeType::KMeansCluster;
        switch (r.method) {
            case groups::Method::KMeans: type = ::gui::NodeType::KMeansCluster; break;
            case groups::Method::DBSCAN: type = ::gui::NodeType::DBSCANCluster; break;
            case groups::Method::Hierarchical: type = ::gui::NodeType::HierarchicalCluster; break;
            case groups::Method::Mixture: type = ::gui::NodeType::GMMCluster; break;
        }
        return add_node(type, std::string("Groups (") + groups_view::MethodLabel(r.method) + ")", groups::NodeParameters(r), step);
    };
    projection_->add_to_graph = [add_node](const groups::ProjectionRequest& r, bool step) {
        ::gui::NodeType type = ::gui::NodeType::PCANode;
        switch (r.method) {
            case groups::ProjectionMethod::PCA: type = ::gui::NodeType::PCANode; break;
            case groups::ProjectionMethod::TSNE: type = ::gui::NodeType::TSNENode; break;
            case groups::ProjectionMethod::UMAP: type = ::gui::NodeType::UMAPNode; break;
        }
        return add_node(type, groups_view::ProjectionLabel(r.method), groups::NodeParameters(r), step);
    };
    // Explore > Series adds the analysis node that does what the tab did (TOFIX129 D6).
    series_->add_to_graph = [add_node](const std::string& type, const std::string& name, std::map<std::string, std::string> params, bool step) {
        const auto node_type = ::gui::ResolveNodeTypeImportName(type);
        if (!node_type) return "No node of type " + type + ".";
        return add_node(*node_type, name, std::move(params), step);
    };
    forecast_->add_to_graph = series_->add_to_graph;
    // Explore > Signal adds the FFT branch or the filter / wavelet steps (TOFIX129 D7).
    signal_->add_to_graph = series_->add_to_graph;
    // Explore > Text adds the TF-IDF / Sentiment / Tokenizer steps or the Word Embeddings branch (TOFIX129 D8).
    text_->add_to_graph = series_->add_to_graph;
    // Explore's Tests and Regression keep what they found as nodes reading the data in use (TOFIX129 D3).
    tests_->keep_as_node = [this](const stats::TestRequest& r) -> std::string {
        const studio::GraphNode* from = NodeOfDataset(active_dataset_);
        if (!from || !node_editor_) return "This data is not a table of this graph's nodes; pick a Data Input or a node result in the list.";
        const std::string name = stats_view::TestName(r) + " (" + (r.values.empty() ? r.groups : r.values) + ")";
        node_editor_->RequestBranchAfter(from->id, ::gui::NodeType::HypothesisTest, HypothesisTestOperator::ParametersFromRequest(r), name);
        return "Added the Hypothesis Test node \"" + name + "\" reading \"" + from->name + "\" (Ctrl+Z on the canvas undoes it). " +
               explore_view::BranchAddedNote();
    };
    regression_->add_to_graph = [this](const stats::RegressionRequest& r) -> std::string {
        const studio::GraphNode* from = NodeOfDataset(active_dataset_);
        if (!from || !node_editor_) return "This data is not a table of this graph's nodes; pick a Data Input or a node result in the list.";
        const std::string name = "Predict " + r.response;
        if (r.polynomial) {
            node_editor_->RequestBranchAfter(from->id, ::gui::NodeType::PolynomialRegressionNode,
                                             {{"feature_col", r.predictors.front()}, {"target_col", r.response}, {"degree", std::to_string(r.degree)}},
                                             name);
        } else {
            node_editor_->RequestBranchAfter(from->id, ::gui::NodeType::LinearRegressionNode,
                                             {{"feature_cols", cyxwiz::FormatColumnList(r.predictors)}, {"target_col", r.response}, {"fit_intercept", "true"}}, name);
        }
        return std::string("Added the ") + (r.polynomial ? "Polynomial" : "Linear") + " Regression node \"" + name + "\" reading \"" +
               from->name + "\" (Ctrl+Z on the canvas undoes it). " + explore_view::BranchAddedNote();
    };
    outliers_->on_open_query = [this](const std::string& sql) { ShowQuery(active_dataset_, sql); };
    missing_->on_drop_rows = [this](const std::string& column, const std::vector<std::string>& texts, bool has_nan) {
        return AddKeepRowsStep(column, texts, has_nan);
    };
    // Profile > Treat as missing > Make them empty in Prepare (TOFIX129 D7a G1):
    // an SQL step that turns the texts into empty cells, so the graph and
    // training see them as missing, not only Explore.
    profile_->on_make_empty = [this](const std::string& column, const std::vector<std::string>& texts) -> std::string {
        const studio::GraphNode* from = NodeOfDataset(active_dataset_);
        if (!from || !node_editor_) return "This data is not a table of this graph's nodes; pick a Data Input or a node result in the list.";
        const auto quote_name = [](const std::string& s) {
            std::string out = "\"";
            for (char c : s) out += c == '"' ? std::string("\"\"") : std::string(1, c);
            return out + "\"";
        };
        const auto quote_text = [](const std::string& s) {
            std::string out = "'";
            for (char c : s) out += c == '\'' ? std::string("''") : std::string(1, c);
            return out + "'";
        };
        std::string list;
        for (const auto& t : texts) list += (list.empty() ? "" : ", ") + quote_text(t);
        const std::string sql = "SELECT * REPLACE (CASE WHEN CAST(" + quote_name(column) + " AS VARCHAR) IN (" + list +
                                ") THEN NULL ELSE " + quote_name(column) + " END AS " + quote_name(column) + ")\nFROM input";
        if (const auto it = canvas_node_.find(from->id); it != canvas_node_.end())
            node_editor_->RequestSubgraphAction(it->second, ::gui::NodeEditor::SubgraphRequest::Expand);
        const std::string name = "Empty " + column + " where " + list;
        node_editor_->RequestSqlStepAfter(from->id, name, sql);
        return "Added the SQL step \"" + name + "\" after \"" + from->name + "\" (Ctrl+Z on the canvas undoes it). " +
               explore_view::StepAddedNote();
    };
    // Missing > Fill in Prepare and Outliers > Flag / Clip / Drop rows (TOFIX129
    // D7a G2): steps on the data path, so training reads their result.
    missing_->on_fill = [add_node](const std::string& column, const std::string& strategy, const std::string& value) {
        std::map<std::string, std::string> params{{"columns", cyxwiz::FormatColumnList({column})}, {"strategy", strategy}};
        if (strategy == "constant") params["value"] = value;
        return add_node(::gui::NodeType::FillMissingValues, "Fill " + column + " (" + strategy + ")", std::move(params), true);
    };
    outliers_->step_blocker = missing_->drop_blocker;
    outliers_->on_add_step = [add_node](const std::string& column, explore::OutlierRule rule, double factor, const char* action) {
        const char* method = rule == explore::OutlierRule::Iqr ? "iqr" : rule == explore::OutlierRule::ZScore ? "zscore" : "modified_z";
        const char* verb = std::string(action) == "flag" ? "Flag" : std::string(action) == "clip" ? "Clip" : "Drop";
        char factor_text[32];
        std::snprintf(factor_text, sizeof(factor_text), "%g", factor);
        return add_node(::gui::NodeType::OutlierDetector, std::string(verb) + " outliers in " + column,
                        {{"columns", cyxwiz::FormatColumnList({column})}, {"method", method}, {"threshold", factor_text}, {"action", action}}, true);
    };
    visualizer_ = std::make_unique<Visualizer>();
    prepare_ = std::make_unique<PrepareView>();
    prepare_->raise_canvas = [this] {
        if (open_node_editor_callback_) open_node_editor_callback_();
    };
    prepare_->show_on_canvas = [this](const std::vector<int>& ids) { ShowOnCanvas(ids); };
    validate_ = std::make_unique<ValidateView>();
    validate_->show_on_canvas = [this](const std::vector<int>& ids) { ShowOnCanvas(ids); };
    results_ = std::make_unique<ResultsView>();
    // Keep as node: the kept file's Data Input and Test Evaluation node,
    // added when CyxWiz Studio draws (brought forward first).
    results_->on_keep = [this](const std::string& path, const std::string& name) {
        if (!node_editor_) return;
        if (open_node_editor_callback_) open_node_editor_callback_();
        node_editor_->AddKeptTest(path, name);
    };
    publish_ = std::make_unique<PublishView>();
    publish_->show_on_canvas = [this](const std::vector<int>& ids) { ShowOnCanvas(ids); };
    readiness_ = std::make_unique<ReadinessView>();
    readiness_->on_profile = [this](const std::string& dataset) { ShowProfile(dataset); };
    readiness_->on_show_node = [this](int id) { ShowOnCanvas({id}); };
    visualizer_->keep_blocker = [this](const std::string& dataset) -> std::string {
        if (!node_editor_) return "No graph is open";
        if (!NodeOfDataset(dataset)) return "This data is not a table of this graph's nodes; pick a Data Input or a node result in the rail";
        return "";
    };
    visualizer_->on_keep = [this](const std::string& dataset, const std::string& title, const std::string& spec_json) -> std::string {
        const studio::GraphNode* from = NodeOfDataset(dataset);
        if (!from || !node_editor_) return "The data's node is no longer in the graph.";
        const std::string name = "Plot: " + title;
        node_editor_->RequestBranchAfter(from->id, ::gui::NodeType::Plot, {{"plot_spec", spec_json}}, name);
        return "Added the Plot node \"" + name + "\" reading \"" + from->name + "\" (Ctrl+Z on the canvas undoes it). " +
               explore_view::BranchAddedNote();
    };
    query_editor_->step_blocker = [this](const std::vector<std::string>& inputs) { return StepBlocker(inputs); };
    query_editor_->on_turn_into_step = [this](const std::string& sql, const std::vector<std::string>& inputs) {
        return TurnIntoStep(sql, inputs);
    };
}

void DataStudioPanel::ShowQuery(const std::string& dataset_name, const std::string& sql) {
    SetActiveDataset(dataset_name);
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Explore;
    explore_tab_ = ExploreTab::Query;
    if (query_editor_) {
        query_editor_->SetQuery(sql);
        query_editor_->ExecuteQuery();
    }
}

void DataStudioPanel::ShowProfile(const std::string& dataset_name) {
    SetActiveDataset(dataset_name);
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Explore;
    explore_tab_ = ExploreTab::Profile;
}

void DataStudioPanel::ShowReadiness() {
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Ready;
    if (readiness_) readiness_->Activate();
}

void DataStudioPanel::ShowResults(ResultsView::View view) {
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Results;
    if (results_) {
        results_->Activate();
        results_->Show(view);
    }
}

void DataStudioPanel::ShowExplore(const std::string& dataset_name, ExploreTab tab, const std::string& column) {
    SetActiveDataset(dataset_name);
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Explore;
    explore_tab_ = tab;
    if (column.empty()) return;
    if (tab == ExploreTab::Profile && profile_) profile_->SelectColumn(column);
    if (tab == ExploreTab::Missing && missing_) missing_->Select(column);
    if (tab == ExploreTab::Outliers && outliers_) outliers_->Select(column);
    if (tab == ExploreTab::Distribution && distribution_) distribution_->Select(column);
    if (tab == ExploreTab::Tests && tests_) tests_->Select(column);
    if (tab == ExploreTab::Regression && regression_) regression_->Select(column);
}

void DataStudioPanel::ShowPrepare(const std::string& dataset_name) {
    SetActiveDataset(dataset_name);
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Prepare;
}

void DataStudioPanel::ShowGroups(groups::Method method) {
    if (groups_) groups_->SelectMethod(method);
    ShowExplore(active_dataset_, ExploreTab::Groups);
}

void DataStudioPanel::ShowProjection(groups::ProjectionMethod method) {
    if (projection_) projection_->SelectMethod(method);
    ShowExplore(active_dataset_, ExploreTab::Projection);
}

void DataStudioPanel::ShowSeries(SeriesView::Look look) {
    if (series_) series_->SelectLook(look);
    ShowExplore(active_dataset_, ExploreTab::Series);
}

void DataStudioPanel::ShowForecast() { ShowExplore(active_dataset_, ExploreTab::Forecast); }

void DataStudioPanel::ShowSignal(SignalView::Look look, bool kernel) {
    if (signal_) signal_->SelectLook(look, kernel);
    ShowExplore(active_dataset_, ExploreTab::Signal);
}

void DataStudioPanel::ShowText(TextView::Look look) {
    if (text_) text_->SelectLook(look);
    ShowExplore(active_dataset_, ExploreTab::Text);
}

ExploreContext DataStudioPanel::MakeExploreContext() const {
    ExploreContext c;
    c.dataset = active_dataset_;
    if (!profile_ || active_dataset_.empty()) return c;
    c.shown = profile_->Shown();
    c.profile = profile_->Current();
    c.missing_texts = profile_->MissingTexts();
    c.profiling = profile_->IsRunning();
    c.error = profile_->Error();
    if (const studio::GraphNode* n = NodeOfDataset(active_dataset_)) {
        c.time_column = n->time_column;
        const auto event = n->parameters.find("event_column");
        const auto label = n->parameters.find("label_column");
        if (event != n->parameters.end() && label != n->parameters.end() && !event->second.empty()) {
            c.target_time = label->second;
            c.target_event = event->second;
        }
    }
    return c;
}

std::string DataStudioPanel::AddKeepRowsStep(const std::string& column, const std::vector<std::string>& texts, bool has_nan) {
    const studio::GraphNode* from = NodeOfDataset(active_dataset_);
    if (!from || !node_editor_) return "The data's node is no longer in the graph.";
    guided::GuidedStep step = explore_view::KeepRowsWithValue(column, texts, has_nan);
    step.saved_context.inputs = {"input"};
    if (const auto profile = profile_ ? profile_->Current() : nullptr) {
        for (const auto& c : profile->columns) step.saved_context.columns["input"].push_back(c.facts.name);
    }
    const guided::SavedStep saved = guided::SaveStep(step);
    if (!saved.generated.ok) {
        std::string why;
        for (const auto& e : saved.generated.errors)
            if (!e.empty()) why += (why.empty() ? "" : "; ") + e;
        return "Could not write the step: " + why;
    }
    const std::string name = "Keep rows with " + column;
    node_editor_->RequestStepAfter(from->id, ::gui::NodeType::SQLQuery, name,
                                   {{guided::kGuidedOpsParameter, guided::ToJson(saved.step)}, {"query", saved.generated.sql}});
    return "Added the guided step \"" + name + "\" after \"" + from->name + "\"; Prepare lists it (Ctrl+Z on the canvas undoes it). " +
           explore_view::StepAddedNote();
}

void DataStudioPanel::AddTransformStep(::gui::NodeType type, std::map<std::string, std::string> parameters, bool compare) {
    visible_ = true;
    ::gui::BringToFront("Data Studio");
    job_ = studio::Job::Prepare;
    if (!prepare_ || !node_editor_) return;
    const studio::GraphNode* from = NodeOfDataset(active_dataset_);
    if (!from) {
        std::vector<const studio::GraphNode*> inputs;
        for (const auto& n : snapshot_.Nodes())
            if (n.type == ::gui::NodeType::DataInput) inputs.push_back(&n);
        if (inputs.empty()) {
            prepare_->Notice("Nothing to transform yet: bring in data first (a Data Input node).");
            return;
        }
        if (inputs.size() > 1) {
            prepare_->Notice("Pick the data to transform in the rail (a Data Input or a node's result), then choose "
                             "Data > Transform again, or use Add a step.");
            return;
        }
        from = inputs.front();
    }
    prepare_->AddAfter(from->id, type, std::move(parameters), compare);
}

void DataStudioPanel::TellProfileItsNode() {
    if (!profile_) return;
    const studio::GraphNode* of = NodeOfDataset(active_dataset_);
    if (!of || of->type != ::gui::NodeType::DataInput) {
        profile_->SetDataInputNode(-1, "");
        return;
    }
    const auto roles = of->parameters.find("column_roles");
    profile_->SetDataInputNode(of->id, roles == of->parameters.end() ? std::string() : roles->second);
}

void DataStudioPanel::SetSounds(AudioPlayer* player, ClipView::GraphMelSource graph_mel) {
    recordings_->Connect(player, std::move(graph_mel));
    prepare_->SetPlayer(player);
}

void DataStudioPanel::SetActiveDataset(const std::string& dataset_name) {
    active_dataset_ = dataset_name;
    if (query_editor_) query_editor_->SetActiveDataset(dataset_name);
    if (profile_) profile_->SetActiveDataset(dataset_name);
    TellProfileItsNode();  // at once, not on the next refresh (a role edit right after a rail click)
    samples_->SetDataset(dataset_name);
    if (visualizer_) visualizer_->SetActiveDataset(dataset_name);
}

void DataStudioPanel::RefreshView() {
    studio::Input in;
    canvas_node_.clear();
    if (node_editor_) {
        const std::string& path = node_editor_->GetCurrentFilePath();
        if (!path.empty()) in.graph_name = std::filesystem::path(path).stem().string();
        const auto& facts = node_editor_->GetNodeRunFacts();
        const auto& nodes = node_editor_->GetNodes();
        in.nodes.reserve(nodes.size());
        std::set<int> seen;
        const auto add = [&](int id, ::gui::NodeType type, const std::string& name,
                             const ::gui::MLNode* node) {
            const auto* parameters = node ? &node->parameters : nullptr;
            if (!seen.insert(id).second) return false;
            studio::GraphNode n;
            n.id = id;
            n.type = type;
            n.name = name;
            if (parameters) {
                // Validate shows a check's (or validator's) rule from its settings,
                // Publish an output's file.
                // Data Inputs too: Profile reads and writes their column roles (D7a G1).
                if (type == ::gui::NodeType::RowCountCheck || type == ::gui::NodeType::DataValidator ||
                    type == ::gui::NodeType::DataInput || studio::IsOutputNode(type))
                    n.parameters = *parameters;
                const auto it = parameters->find("file_path");
                if (it != parameters->end()) n.file_path = it->second;
                if (type == ::gui::NodeType::DataInput) {
                    if (const auto f = parameters->find("folder_path"); f != parameters->end()) n.folder_path = f->second;
                    if (const auto c = parameters->find("labels_csv"); c != parameters->end()) n.labels_csv = c->second;
                }
                const auto registry = parameters->find("dataset_name");
                if (type == ::gui::NodeType::DataInput && registry != parameters->end()) n.dataset_name = registry->second;
                const auto time = parameters->find("time_column");
                if (type == ::gui::NodeType::DataInput && time != parameters->end()) n.time_column = time->second;
                const auto mode = parameters->find("balance_mode");
                if (type == ::gui::NodeType::DataLoader && mode != parameters->end()) n.balance = mode->second;
            }
            if (const auto f = facts.find(id); f != facts.end()) {
                n.stale = f->second.stale;
                n.ran = !n.stale;
                n.rows = f->second.rows;
                n.columns = f->second.columns;
                n.seconds = f->second.seconds;
                n.outcome = f->second.outcome;
                n.error = f->second.error;
                n.output_dataset = f->second.output_dataset;
                n.finished_at = f->second.finished_at;
                n.finished_unix_ms = f->second.finished_unix_ms;
                n.completion_id = f->second.completion_id;
                n.written_path = f->second.written_path;
                n.fitted_state = f->second.fitted_state;
                if (node) {
                    for (const auto& [pin, table] : f->second.pin_outputs)
                        n.pin_tables.emplace_back(studio::PinTableName(*node, pin), table);
                }
            }
            in.nodes.push_back(std::move(n));
            return true;
        };
        std::unordered_map<int, const ::gui::SubgraphData*> groups;
        for (const auto& data : node_editor_->GetSubgraphs()) groups.emplace(data.subgraph_node_id, &data);
        SubgraphIndex index(nodes, node_editor_->GetLinks());
        for (const auto& node : nodes) {
            if (!add(node.id, node.type, node.name, &node)) continue;
            if (node.type != ::gui::NodeType::Subgraph) continue;
            const auto group = groups.find(node.id);
            if (group == groups.end()) continue;
            const auto& data = *group->second;
            const auto order = index.Order(data);
            const auto role = node.parameters.find(kRecipeRoleParameter);
            if (role != node.parameters.end() && role->second == kPreparationRecipeRole) {
                auto& wrapper = in.nodes.back();
                wrapper.recipe = true;
                wrapper.recipe_output = PreparationRecipeOutput(node, data, order);
                wrapper.recipe_steps.reserve(order.steps.size());
                for (const auto* step : order.steps) wrapper.recipe_steps.push_back(step->id);
            }
            // add() may reallocate in.nodes. Borrow only the editor's nodes.
            for (const auto* step : order.steps) {
                if (!data.expanded) canvas_node_[step->id] = node.id;
                add(step->id, step->type, step->name, step);
            }
        }
        studio::ConnectInputs(in.nodes, nodes, node_editor_->GetLinks());
    }
    for (const auto& entry : DatasetCatalog::Instance().List()) {
        studio::Dataset d;
        d.name = entry.name;
        d.label = entry.label;
        d.rows = entry.rows;
        d.columns = entry.columns;
        d.tabular = IsTabularDataset(entry);
        d.images = entry.modality == DatasetModality::Image && !d.tabular;
        if (!d.tabular && entry.modality == DatasetModality::Audio) d.unit = "clips";
        if (!d.tabular && entry.modality == DatasetModality::PairedSpeech) d.unit = "recordings with text";
        if (!d.tabular) {
            const ImageIndexStatus index = d.images ? GetImageIndexStatus(d.name) : GetSoundIndexStatus(d.name);
            if (index.state == ImageIndexStatus::State::Building)
                in.image_index_progress[d.name] = studio::Thousands(static_cast<int64_t>(index.done)) + " of " + studio::Thousands(static_cast<int64_t>(index.total));
        }
        in.datasets.push_back(std::move(d));
    }
    ReleaseSoundIndexesOfUnloadedSets();
    // Validate and Publish use the first connected input in pin order.
    std::string pipeline_error;
    if (node_editor_ && (job_ == studio::Job::Validate || job_ == studio::Job::Publish)) {
        const auto links = node_editor_->GetDataPipelineLinks(&pipeline_error);
        std::unordered_map<int, ::gui::NodeEditor::DataLink> first;
        first.reserve(links.size());
        for (const auto& link : links) {
            auto [it, inserted] = first.emplace(link.to, link);
            if (!inserted && link.pin < it->second.pin) it->second = link;
        }
        for (auto& n : in.nodes) {
            if (n.type != ::gui::NodeType::RowCountCheck && n.type != ::gui::NodeType::DataValidator &&
                !studio::IsOutputNode(n.type)) continue;
            n.input_from.clear();
            if (const auto it = first.find(n.id); it != first.end()) n.input_from.push_back(it->second.from);
        }
    }
    if (results_) {
        in.preview_runs = results_->PreviewRunCount();
        in.test_rows = results_->TestRowCount();
        // A finished cross-validation or learning curve, as a test run.
        for (const auto& folds : {results_->CrossValidation(), results_->LearningCurve()}) {
            if (const auto last = folds->LastFinished())
                in.evaluations.push_back({last->words.stage, last->words.line, last->finished_at, last->words.failed,
                                          last->words.cancelled, last->finished_unix_ms});
        }
        results_->graph_name = in.graph_name;
        results_->graph_open = node_editor_ != nullptr;
    }
    view_ = studio::Build(in);
    snapshot_ = studio::GraphSnapshot(std::move(in.nodes));
    // Nothing picked yet: Explore opens on what training reads (TOFIX129 D7a),
    // so the plots show the data the model sees, not the raw input.
    if (active_dataset_.empty() && !view_.training.dataset.empty()) SetActiveDataset(view_.training.dataset);
    else TellProfileItsNode();  // SetActiveDataset already updates Profile.
    if (prepare_) prepare_->SetGraph(node_editor_, snapshot_, view_.jobs[static_cast<size_t>(studio::Job::Prepare)].node_ids);
    if (validate_) validate_->SetGraph(node_editor_, snapshot_, active_dataset_, pipeline_error);
    if (publish_) publish_->SetGraph(node_editor_, snapshot_.Nodes(), active_dataset_);
    if (readiness_) {
        readiness_->SetSplitSets(view_.split_sets, view_.balance);
        // The tab's caption says what the last check found ("5 · no leakage").
        const std::string caption = readiness_->Caption();
        if (!caption.empty()) view_.jobs[static_cast<size_t>(studio::Job::Ready)].state = caption;
    }
}

namespace {
// The rail normally passes a registry name. Resolve it without rebuilding
// the catalog, and never pick a node arbitrarily for a shared display label.
const studio::GraphNode* TableNode(const std::vector<studio::GraphNode>& nodes, const std::string& table,
                                   bool include_inputs) {
    if (table.empty()) return nullptr;
    const auto find = [&](const std::string& name) -> const studio::GraphNode* {
        for (const auto& n : nodes)
            if (n.error.empty() && n.output_dataset == name) return &n;
        if (include_inputs) {
            for (const auto& n : nodes)
                if (n.type == ::gui::NodeType::DataInput && n.error.empty() && n.dataset_name == name) return &n;
        }
        return nullptr;
    };
    if (const auto* exact = find(table)) return exact;
    std::string registry;
    for (const auto& e : DatasetCatalog::Instance().List()) {
        if (e.name == table) return nullptr;  // Catalog entry without a producing node.
        if (e.label != table) continue;
        if (!registry.empty()) return nullptr;
        registry = e.name;
    }
    return registry.empty() ? nullptr : find(registry);
}
}  // namespace

const studio::GraphNode* DataStudioPanel::NodeMaking(const std::string& table) const {
    return TableNode(snapshot_.Nodes(), table, false);
}

std::string DataStudioPanel::AddNodeReading(const std::string& dataset, const std::string& type, const std::string& name,
                                            std::map<std::string, std::string> parameters, bool step, const std::string& second_dataset) {
    if (!node_editor_) return "No graph is open.";
    const auto node_type = ::gui::ResolveNodeTypeImportName(type);
    if (!node_type) return "No node of type " + type + ".";
    RefreshView();  // the graph as it is now (Data Studio may be closed)
    const studio::GraphNode* from = NodeOfDataset(dataset);
    if (!from) return "\"" + dataset + "\" is not a table of this graph's nodes: pick a Data Input's table or a node result.";
    int second_id = -1;
    std::string second_name;
    if (!second_dataset.empty()) {
        const studio::GraphNode* second = NodeOfDataset(second_dataset);
        if (!second) return "\"" + second_dataset + "\" is not a table of this graph's nodes: pick a Data Input's table or a node result.";
        second_id = second->id;
        second_name = second->name;
    }
    const std::string from_name = from->name;
    node_editor_->RequestNodeAfter(from->id, *node_type, std::move(parameters), name, !step, second_id);
    return "Added the node \"" + name + "\" " + (step ? "after" : "reading") + " \"" + from_name + "\"" +
           (second_id >= 0 ? ", with \"" + second_name + "\" into its second input" : std::string()) +
           " (Ctrl+Z on the canvas undoes it). " + (step ? explore_view::StepAddedNote() : explore_view::BranchAddedNote());
}

const studio::GraphNode* DataStudioPanel::NodeOfDataset(const std::string& dataset) const {
    return TableNode(snapshot_.Nodes(), dataset, true);
}

std::string DataStudioPanel::StepBlocker(const std::vector<std::string>& inputs) const {
    if (!node_editor_) return "No graph is open";
    if (inputs.empty()) return "The query reads no table of the graph";
    if (inputs.size() > 1) return "It reads " + std::to_string(inputs.size()) + " tables; an SQL step reads one input";
    const studio::GraphNode* from = NodeMaking(inputs.front());
    if (!from) return "\"" + inputs.front() + "\" is not a result of this graph's nodes (run the graph first)";
    if (from->type != ::gui::NodeType::SQLQuery)
        return "\"" + inputs.front() + "\" comes from \"" + from->name + "\"; a query step can follow an SQL step";
    return "";
}

std::string DataStudioPanel::TurnIntoStep(const std::string& sql, const std::vector<std::string>& inputs) {
    if (!StepBlocker(inputs).empty()) return "";
    const studio::GraphNode* from = NodeMaking(inputs.front());
    if (!from || from->type != ::gui::NodeType::SQLQuery) return {};
    // A collapsed recipe opens first so the step joins it on the canvas.
    if (const auto it = canvas_node_.find(from->id); it != canvas_node_.end())
        node_editor_->RequestSubgraphAction(it->second, ::gui::NodeEditor::SubgraphRequest::Expand);
    node_editor_->RequestSqlStepAfter(from->id, from->name + " (query)", sqledit::StepQueryFromScratch(sql, inputs.front()));
    return "Added the SQL step \"" + from->name + " (query)\" after \"" + from->name +
           "\" (it takes over what read that step). It shows on the canvas (Ctrl+Z there undoes it); run the graph to fill it.";
}

void DataStudioPanel::ShowOnCanvas(const std::vector<int>& node_ids) {
    if (!node_editor_ || node_ids.empty()) return;
    std::vector<int> ids;
    for (int id : node_ids) {
        const auto it = canvas_node_.find(id);
        const int shown = it == canvas_node_.end() ? id : it->second;
        if (std::find(ids.begin(), ids.end(), shown) == ids.end()) ids.push_back(shown);
    }
    if (open_node_editor_callback_) open_node_editor_callback_();
    node_editor_->ShowNodes(std::move(ids));
}

}  // namespace cyxwiz
