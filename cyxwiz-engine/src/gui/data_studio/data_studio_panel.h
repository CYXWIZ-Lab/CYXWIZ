#pragma once

// Data Studio (TOFIX148, approved mockup v8): the open graph's data work in
// one place, as seven jobs: Bring in, Explore (Query, Profile, Missing, Outliers, Correlation,
// Distribution, Visualize),
// Prepare, Validate, ML readiness, Publish, Results. A rail lists the data
// (the graph's Data Inputs, node results, published files, other datasets),
// each job shows the graph nodes that do it ("In the graph", Show on
// canvas), and the status bar the last run. Everything here is a node in the
// graph: changes show on the canvas, and runs go through the Data Pipeline
// executor. The model is core/data_studio_presentation.

#include "../../core/data_studio_presentation.h"
#include "query_editor.h"
#include "profile_view.h"
#include "leave_out_action.h"
#include "samples_view.h"
#include "../clip_view.h"
#include "missing_view.h"
#include "outliers_view.h"
#include "correlation_view.h"
#include "distribution_view.h"
#include "tests_view.h"
#include "time_to_event_view.h"
#include "regression_view.h"
#include "groups_view.h"
#include "projection_view.h"
#include "plugins_view.h"
#include "series_view.h"
#include "signal_view.h"
#include "text_view.h"
#include "forecast_view.h"
#include "prepare_view.h"
#include "readiness_view.h"
#include "validate_view.h"
#include "publish_view.h"
#include "results_view.h"
#include "visualizer.h"
#include <imgui.h>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gui {
class NodeEditor;
}

namespace cyxwiz {

class SoundGalleryView;

class DataStudioPanel {
public:
    // Explore's tabs, in the order they show.
    // Samples shows only for a dataset whose samples have a preview (images, recordings).
    enum class ExploreTab { Query, Profile, Samples, Missing, Outliers, Correlation, Distribution, Tests, Regression, TimeToEvent, Groups, Projection, Series, Forecast, Signal, Text, Visualize, Plugins };

    DataStudioPanel();
    ~DataStudioPanel() = default;

    void Render();

    // The dataset Explore shows (a registry name).
    void SetActiveDataset(const std::string& dataset_name);
    const std::string& GetActiveDataset() const { return active_dataset_; }

    bool IsVisible() const { return visible_; }
    void SetVisible(bool visible) { visible_ = visible; }
    bool* GetVisiblePtr() { return &visible_; }

    // The graph the jobs read (MainWindow's Node Editor).
    void SetNodeEditor(::gui::NodeEditor* editor) {
        node_editor_ = editor;
        leave_out_.SetEditor(editor);
    }

    // Show graph / Show on canvas raise CyxWiz Studio through this.
    void SetOpenNodeEditorCallback(std::function<void()> cb) { open_node_editor_callback_ = std::move(cb); }

    // Explore > Plugins shows the Plugin Manager through this.
    void SetOpenPluginManagerCallback(std::function<void()> cb) {
        if (plugins_) plugins_->open_plugin_manager = std::move(cb);
    }

    // Explore > Samples plays recordings with this, one sound at a time with
    // the Engine's other windows, and shows the open graph's Mel of them.
    void SetSounds(AudioPlayer* player, ClipView::GraphMelSource graph_mel);
    // The project closes: what Samples and Prepare play stops.
    void StopSounds() {
        samples_->Leave();
        prepare_->Leave();
    }

    // Opens Explore > Profile on a dataset (a dashboard's "Edit roles").
    void ShowProfile(const std::string& dataset_name);

    // Adds the node `type` (an import name) after the node whose result is
    // `dataset` (`step`) or as a branch reading it, with `second_dataset`'s
    // node into its second input when given (Tools > Linear Algebra's Add as
    // a step / Keep as a node). Returns what happened, for the caller to show.
    std::string AddNodeReading(const std::string& dataset, const std::string& type, const std::string& name,
                               std::map<std::string, std::string> parameters, bool step, const std::string& second_dataset = {});

    // Opens an Explore tab on a dataset, at a column when given (Data >
    // Explore, Profile's missing counts).
    void ShowExplore(const std::string& dataset_name, ExploreTab tab, const std::string& column = {});
    // Opens Prepare on a dataset (a Plot node's "Open in Data Studio" on an
    // image step: the graph's image steps there).
    void ShowPrepare(const std::string& dataset_name);
    // Explore > Groups / Projection on a method, for the data in use (Tools > Clustering and Projection).
    void ShowGroups(groups::Method method);
    void ShowProjection(groups::ProjectionMethod method);
    // Explore > Series on a look, for the data in use (Tools > Time Series).
    void ShowSeries(SeriesView::Look look);
    // Explore > Forecast, for the data in use (Tools > Time Series > Forecasting).
    void ShowForecast();
    // Explore > Signal on a look, for the data in use (Tools > Signal Processing); `kernel`: Filter in Kernel mode.
    void ShowSignal(SignalView::Look look, bool kernel = false);
    // Explore > Text on a look, for the data in use (Tools > Text, Data > Tokenization).
    void ShowText(TextView::Look look);

    // Data > Transform (TOFIX129 D2): opens Prepare and adds a step of `type`
    // after the data in use (a Data Input or a node's result; the graph's
    // only Data Input when none is picked), picked; `compare` opens Compare
    // methods on it (Feature Scaling).
    void AddTransformStep(::gui::NodeType type, std::map<std::string, std::string> parameters = {}, bool compare = false);

    // Opens Explore > Query on a dataset with this SQL in the editor (a
    // dashboard's "Open in Data Studio", the Asset Browser); it runs.
    void ShowQuery(const std::string& dataset_name, const std::string& sql);

    // Opens Results on one of its views (a test finished, Train > Test >
    // View / Compare test results, Tools > Evaluation).
    void ShowResults(ResultsView::View view);
    // ML readiness (the Data Split card's "Show the split in Data Studio").
    void ShowReadiness();
    // Results > Test: MainWindow hands it each finished test and its "Run
    // test again".
    TestView* GetTestView() { return results_ ? &results_->Test() : nullptr; }
    // Results > Cross-validation / Learning curve: MainWindow runs them and
    // reports into them.
    std::shared_ptr<FoldsView> GetFoldsView(ResultsView::View view) const {
        if (!results_) return nullptr;
        return view == ResultsView::View::LearningCurve ? results_->LearningCurve() : results_->CrossValidation();
    }

    // Query results open in the Table Viewer through this (MainWindow): the
    // result and its tab's name.
    void SetOpenTableCallback(std::function<void(std::shared_ptr<arrow::Table>, const std::string&)> cb) {
        if (query_editor_) query_editor_->on_open_table = std::move(cb);
    }

private:
    std::unique_ptr<QueryEditor> query_editor_;
    std::unique_ptr<ProfileView> profile_;
    LeaveOutAction leave_out_;  // of samples_
    std::unique_ptr<SamplesView> samples_;
    ImageGalleryView* images_ = nullptr;     // samples_'s two kinds
    SoundGalleryView* recordings_ = nullptr;
    bool samples_shown_ = false;             // drawn in this frame
    bool prepare_shown_ = false;
    bool results_shown_ = false;
    std::unique_ptr<MissingView> missing_;
    std::unique_ptr<OutliersView> outliers_;
    std::unique_ptr<CorrelationView> correlation_;
    std::unique_ptr<DistributionView> distribution_;
    std::unique_ptr<TestsView> tests_;
    std::unique_ptr<RegressionView> regression_;
    std::unique_ptr<TimeToEventView> time_to_event_;
    std::unique_ptr<GroupsView> groups_;
    std::unique_ptr<ProjectionView> projection_;
    std::unique_ptr<PluginsView> plugins_;
    std::unique_ptr<SeriesView> series_;
    std::unique_ptr<ForecastView> forecast_;
    std::unique_ptr<SignalView> signal_;
    std::unique_ptr<TextView> text_;
    std::unique_ptr<PrepareView> prepare_;
    std::unique_ptr<ValidateView> validate_;
    std::unique_ptr<PublishView> publish_;
    std::unique_ptr<ResultsView> results_;
    std::unique_ptr<ReadinessView> readiness_;
    std::unique_ptr<Visualizer> visualizer_;

    ::gui::NodeEditor* node_editor_ = nullptr;
    std::function<void()> open_node_editor_callback_;

    std::string active_dataset_;
    bool visible_ = true;
    studio::Job job_ = studio::Job::Explore;
    ExploreTab explore_tab_ = ExploreTab::Query;

    // The shell's view, rebuilt from the graph twice a second.
    studio::View view_;
    double view_time_ = -1.0;
    std::map<int, int> canvas_node_;  // a step of a collapsed recipe -> the recipe (Show on canvas)
    studio::GraphSnapshot snapshot_;  // the graph as last read (Turn into SQL step)
    float rail_width_ = 250.0f;
    // Narrower than the rail plus this, the rail stacks above the job.
    static constexpr float kMinJobWidth = 420.0f;

    void RefreshView();
    // The node whose last run made `table` (a name a query used), or null.
    const studio::GraphNode* NodeMaking(const std::string& table) const;
    // The node whose table `dataset` is: a node's last result or a Data Input's dataset (null: none).
    const studio::GraphNode* NodeOfDataset(const std::string& dataset) const;
    std::string StepBlocker(const std::vector<std::string>& inputs) const;
    std::string TurnIntoStep(const std::string& sql, const std::vector<std::string>& inputs);
    void ShowOnCanvas(const std::vector<int>& node_ids);
    void RenderWindow();
    void RenderHeader();
    // Beside the job (height = the body's), or stacked above it in a narrow
    // panel (height 0: as tall as its lists, at most max_height).
    void RenderRail(float height, float max_height = 0.0f);
    void RenderJobTabs();
    void RenderNodeStrip(const studio::JobView& job);
    void RenderJobBody();
    void RenderExplore();
    ExploreContext MakeExploreContext() const;
    // Missing's "Drop these rows in Prepare": a guided Keep rows step after the dataset's node.
    std::string AddKeepRowsStep(const std::string& column, const std::vector<std::string>& texts, bool has_nan);
    void RenderBringIn();
    void RenderStatusBar();
    // Tells Profile which Data Input node the active table is, and the roles
    // that node holds (D7a G1), so the roles set there reach the node.
    void TellProfileItsNode();
};

}  // namespace cyxwiz
