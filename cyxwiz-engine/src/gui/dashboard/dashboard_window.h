#pragma once

// The Dashboard window (TOFIX134 P3.8, approved board 13): a Dashboard node's
// data at its position, shown as a summary strip and a grid of widgets (KPIs,
// tables, every plot type) that start from an automatic layout. One shared
// filter: clicking a bar, slice or bin filters every other widget. Fields are
// listed with their roles (edited in Data Studio). The layout and filters are
// saved in the node (on_spec_changed). UI thread only.
//
// Visualize mode (P3.11, board 15): Data Studio's Visualize tab is the same
// window drawn inside the tab: a list of plots, the selected one large, its
// settings; no filters or summary; plots live for the session.

#include "../../core/dashboard/dashboard_model.h"
#include "../../core/dashboard/dashboard_session.h"
#include "../../core/dataset_contract.h"
#include "../../core/dataset_profiler.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <imgui.h>

namespace cyxwiz::plot {
class PlotView;
class PlotWindow;
}

namespace cyxwiz::dashboard {

class SamplesCard;
struct SparseSummary;

class DashboardWindow {
public:
    enum class Mode { Dashboard, Visualize };
    explicit DashboardWindow(std::string id, Mode mode = Mode::Dashboard);
    ~DashboardWindow();

    bool visible = false;
    std::function<void()> draw_header;                               // the node's data state (shared with Plot nodes)
    std::function<void(const std::string& json)> on_spec_changed;    // save the layout in the node
    std::function<void(const std::string& dataset)> on_edit_roles;   // open Data Studio's Profile on the dataset
    // Open Data Studio's Query tab on the dataset with this SQL (Open in Data Studio, Open in Query tab).
    std::function<void(const std::string& dataset, const std::string& sql)> on_open_query;
    // Visualize: "Keep as Plot node" adds a Plot node with this plot to the
    // graph, reading the node that made the data; `keep_blocker` says why it
    // cannot ("" when it can). on_keep returns what it did, for the note.
    std::function<std::string(const std::string& dataset)> keep_blocker;
    std::function<std::string(const std::string& dataset, const std::string& title, const std::string& spec_json)> on_keep;

    void SetSpecJson(const std::string& json);
    // The layout as last saved to the node (to notice a change made elsewhere: undo, reload).
    const std::string& SavedJson() const { return saved_json_; }
    // The data at the node: a registry dataset (catalog name) and how to call it.
    void SetData(const std::string& dataset_name, const std::string& title);
    void ClearData(const std::string& message);
    void Render();
    // Visualize mode: draws into the current window (the Data Studio tab).
    void RenderEmbedded();
    // Selects a widget (its settings open) and brings the window forward.
    void Select(const std::string& widget_id);
    // Shown and brought to the front on the next frame.
    void Focus();
    // The windows are not drawn now (CyxWiz Studio is closed): what plays stops.
    void Leave();

private:
    void EnsureProfile();
    void RebuildContract();
    void SaveIfChanged();
    void AddWidget(const std::string& kind_id);
    std::string FirstField(FieldNeed need, const std::string& other = {}) const;
    void DrawToolbar();
    void DrawVisualizeToolbar();
    void DrawPlotList();
    void RemoveWidget(const std::string& widget_id);
    void DrawFilters();
    void DrawFields(float width);
    void DrawStrip();
    void DrawGrid(float width);
    void DrawCard(WidgetSpec& w, float width, float height);
    void DrawSamples(WidgetSpec& w, const WidgetResult& result, const ImVec2& size);
    void DrawSamplesSettings(SamplesSpec& s);
    // Before anything is drawn (a card's pictures are in the frame it is drawn
    // in): the cards whose widget is gone go, one no longer drawn stops playing.
    void TidySamples();
    // The values or range a widget selected: drawn in full colour, the rest dimmed.
    void HighlightOf(const WidgetSpec& w, std::vector<std::string>& picked, double& lo, double& hi) const;
    // A click on a bar, slice or bin of a widget's plot filters the other
    // widgets (the same click again clears it).
    void ApplyClick(const WidgetSpec& w, plot::PlotView& view);
    // Plots opened large, each in its own window (the card keeps its plot).
    void DrawLargeViews();
    void DrawSettings(float width);
    void OpenInPlotWindow(WidgetSpec& w);
    // The table as people call it (queries shown or opened elsewhere name it so).
    std::string ShownName() const;
    void FinishExport();
    // Sparse features (TOFIX134 P3, board 19; dashboard_sparse.cpp): no SQL
    // profile; a summary of the matrix, a label filter, fixed cards.
    // Text columns' words, split once and saved (core/dashboard/text_words.h).
    void EnsureWords();
    std::set<std::string> words_started_;
    uint64_t words_generation_ = ~0ull;
    void StartSparseSummary();
    void DrawSparse();
    bool sparse_ = false;
    std::shared_ptr<SparseSummary> sparse_summary_;
    std::set<std::string> sparse_keep_;
    uint64_t sparse_task_ = 0;
    bool sparse_dirty_ = true;
    std::string sparse_error_;
    std::map<std::string, std::unique_ptr<plot::PlotView>> sparse_views_;

    std::string id_;
    Mode mode_ = Mode::Dashboard;
    bool scroll_to_selected_ = false;
    double roles_at_ = 0;
    std::string title_;
    std::string dataset_;
    std::string message_ = "Not read yet: refresh to read the data at this node.";
    DashboardSpec spec_;
    std::string saved_json_;
    DashboardSession session_;
    std::shared_ptr<DatasetProfile> profile_;
    uint64_t profiled_generation_ = ~0ull;
    uint64_t profile_task_ = 0;
    std::string profile_error_;
    DatasetContract contract_;
    std::string target_;
    ColumnLooks looks_;              // made with the profile
    std::string index_of_;           // the loaded set whose index dataset_ is; empty: no such table
    std::string source_;             // the file the data was read from, as the catalog has it
    std::string beside_;             // its folder: where the files are that a cell names without one
    std::map<std::string, std::unique_ptr<SamplesCard>> samples_;  // by widget id
    std::map<std::string, std::unique_ptr<plot::PlotView>> views_;
    std::map<std::string, uint64_t> view_versions_;
    struct LargeView {
        bool open = true;
        std::unique_ptr<plot::PlotView> view;
        uint64_t version = ~0ull;
    };
    std::map<std::string, LargeView> large_;  // by widget id
    std::string selected_;
    std::unique_ptr<plot::PlotWindow> editor_;
    std::string editing_;
    char title_buf_[128] = {};
    std::string title_for_;
    std::shared_ptr<int> alive_ = std::make_shared<int>(0);
    bool editor_released_ = false;  // the plot editor let go of a dataset that is gone
    void ReleaseEditorIfGone();
    // Export PNG: the centre is read back the frame after the click.
    struct Capture {
        bool ready = false;
        std::vector<unsigned char> png;
    };
    std::shared_ptr<Capture> capture_;
    int capture_frame_ = 0;
    ImVec2 centre_min_, centre_max_;
    std::string note_;
    double note_until_ = 0;
    std::string sql_for_;   // the widget whose SQL is shown (View SQL)
};

}  // namespace cyxwiz::dashboard
