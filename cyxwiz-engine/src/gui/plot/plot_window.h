#pragma once

// The Plot window (TOFIX134 P1 step 1.5, approved board 1): a plot-type
// list, one PlotView, and the data and encodings of the plot. Replaces the
// Table Viewer's Quick Plot; later it hosts the Plot node (P2) and grows into
// the Dashboard (P3). Data is prepared off the UI thread.

#include "column_picker.h"
#include "plot_image_source.h"
#include "plot_view.h"
#include "../../core/plot/decision_boundary_source.h"
#include "../../core/plot/plot_prepare.h"

#include <array>
#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {
class DataTable;
}

namespace cyxwiz::plot {

class PlotImagesView;

// The user's decision boundary defaults (Preferences > Studio).
BoundaryDefaults UserBoundaryDefaults();

// A tinted card the width of the area, as tall as `body` draws: the banners
// over a plot (out of date, unavailable, failed, a network's state).
void DrawPlotBanner(const ImVec4& tint, const std::function<void()>& body);

// A network's decision boundary banner (TOFIX134 S2 D3, one for the Plot
// node's header and the Model window's Decision boundary tab): not trained
// yet (Train), the graph changed after training (Train again), no test of
// this model yet (Run Test).
enum class NetworkBanner { None, NotTrained, Changed, NotTested };
inline NetworkBanner NetworkBannerFor(bool trained, bool changed, bool tested) {
    return !trained ? NetworkBanner::NotTrained
           : changed ? NetworkBanner::Changed
           : !tested ? NetworkBanner::NotTested
                     : NetworkBanner::None;
}
// Its words and its one action (not drawn when the callback is empty).
// `not_trained` is the Not trained line (it names the layer); nothing is
// drawn for None.
void DrawNetworkBanner(NetworkBanner banner, const std::string& not_trained, const std::function<void()>& train,
                       const std::function<void()>& run_test);

class PlotWindow {
public:
    explicit PlotWindow(std::string id);
    ~PlotWindow();

    // Shows `table` (named `source_name`) with `spec`. row_limit > 0: the
    // table holds only the first row_limit of total_rows rows.
    void Open(const std::string& source_name, std::shared_ptr<DataTable> table, PlotSpec spec, size_t row_limit = 0,
              size_t total_rows = 0);
    // New data for the same source (a read again): the spec is kept.
    void SetTable(std::shared_ptr<DataTable> table, size_t row_limit = 0, size_t total_rows = 0);
    const std::string& SourceName() const { return source_name_; }

    // Plot node (TOFIX134 P2): an Arrow table, read off the UI thread. With
    // no columns chosen yet a first plot is picked (a label column's counts,
    // else the first numeric column's histogram).
    void SetArrowTable(const std::string& source_name, std::shared_ptr<arrow::Table> table, size_t row_limit = 0,
                       size_t total_rows = 0);
    // No data (not connected, not available, not read yet): the message
    // shows where the plot would be.
    void ClearData(const std::string& source_name, const std::string& message);
    void SetSpec(PlotSpec spec);
    const PlotSpec& Spec() const { return spec_; }
    // Drawn instead of the source line (the node's status and actions).
    std::function<void()> draw_header;
    // The plot type, columns or labels changed (saved in the node).
    std::function<void(const PlotSpec&)> on_spec_changed;

    // A Plot node on images (TOFIX137): its pictures instead of a table,
    // until File list asks for the images' list as a table. nullopt: a table.
    void SetImageSource(const std::optional<ImageSource>& source);
    // A Plot node on a trainer's Model pin (decision boundary, TOFIX134
    // slice S1): the fitted model and its rows; null for a table. Set before
    // SetArrowTable: with no plot chosen yet a classic model opens as its
    // decision boundary.
    void SetBoundarySource(std::shared_ptr<const BoundarySource> source);
    // The trainer whose Model output the plot is linked to ("" when none) and
    // whether its run is reading it now: before the boundary is drawn the
    // side names the model instead of asking for a link.
    void SetBoundaryLink(const std::string& model_node, bool reading);
    // Opens a dataset in Data Studio (the decision boundary's test results).
    std::function<void(const std::string& dataset)> on_open_dataset;
    bool ShowsImages() const { return has_images_ && !spec_.image_file_list; }
    PlotImagesView& Images() { return *images_; }

    void Render();
    // The same plot drawn into the current window or child, without its own
    // window and without the plot-type list (the Model window's Decision
    // boundary tab, TOFIX134 S3): the header, the plot and the side settings.
    void RenderEmbedded();
    bool visible = false;
    // Where the window first opens (screen pixels; unset: ImGui's default),
    // so several windows opened together do not cover each other.
    ImVec2 first_position = ImVec2(-1.0f, -1.0f);
    // Shown and brought to the front on the next frame.
    void Focus();

private:
    void Rebuild();
    void Poll();
    // What the plot view is drawn with (export name, Python, a boundary's toolbar).
    PlotView::Options ViewOptions();
    // The window's contents: the header, the plot-type list (`kinds_list`),
    // the plot and the settings.
    void DrawBody(const PlotView::Options& vo, bool kinds_list);
    void DrawKinds();
    // The plot, or the reason there is none (no table).
    void DrawTableArea(const PlotView::Options& vo);
    // The plot types for images (plot_window_images.cpp): Before and after
    // or Gallery, and the table kinds disabled while pictures show.
    void DrawImageKinds();
    void ChooseKind(const KindInfo& k);
    void DrawSettings();
    bool DrawColours(float width);
    // ROWS section (TOFIX134 P2 board 6); true when the selection changed.
    bool DrawRows(float width);
    // Column names and types of the table, then their summaries (range,
    // share not 0, one value) for the column picker, read off the UI thread
    // for an Arrow table.
    void ReadColumns();
    size_t TableRows() const;
    std::string PythonScript() const;
    int ColumnIndex(const std::string& name) const;
    // Decision boundary (plot_window_boundary.cpp): the model runs off the UI
    // thread; the heading above the plot, View and Shading in the plot's
    // toolbar, and the settings at the side (true when one changed).
    void RebuildBoundary();
    void DrawBoundaryHeading();
    void DrawBoundaryViews();
    bool DrawBoundarySettings(float width);
    std::string BoundaryScript() const;
    const BoundaryMap* ShownBoundary() const;
    // The test rows' confusion matrix: a Plot window of the Confusion kind
    // on the predictor's table (its target against its prediction column).
    bool CanOpenBoundaryConfusion() const;
    void OpenBoundaryConfusion();  // sets its data; Focus() shows it
    std::shared_ptr<const BoundarySource> boundary_;
    std::string boundary_link_;  // SetBoundaryLink
    bool boundary_reading_ = false;
    std::unique_ptr<PlotWindow> confusion_;
    // A drawing found the model busy (Prepared::busy): ImGui time to prepare
    // it again (-1: none). Asked while the window draws, so a hidden window
    // never takes the model.
    double boundary_retry_at_ = -1.0;

    std::string id_;
    std::string source_name_;
    std::shared_ptr<DataTable> table_;
    std::shared_ptr<arrow::Table> arrow_table_;
    std::string empty_message_ = "No table. Open a table in the Table Viewer and choose Plot on a column.";
    std::vector<std::string> headers_;
    std::vector<bool> numeric_;
    // A trained tree model's table (TOFIX134 P4.7): each tree's name, for
    // the "Tree N of M" picker (empty for other tables).
    std::vector<std::string> model_tree_names_;
    std::vector<ColumnSummary> columns_;
    std::future<std::vector<ColumnSummary>> columns_job_;
    ColumnPicker picker_;
    // Text of each filter condition's value (spec_.conditions[i].value).
    std::vector<std::array<char, 128>> condition_values_;
    size_t row_limit_ = 0, total_rows_ = 0;
    PlotSpec spec_;
    PlotView view_;
    std::unique_ptr<PlotImagesView> images_;
    bool has_images_ = false;
    std::future<Prepared> job_;
    // Set when the window goes: a long image job (mean per class) stops reading.
    std::shared_ptr<std::atomic<bool>> stop_ = std::make_shared<std::atomic<bool>>(false);
    bool busy_ = false;
    bool dirty_ = false;
    char title_buf_[256] = {};
    // Positive class field (ROC, PR, calibration), kept in step with spec_.
    char positive_buf_[128] = {};
    std::string positive_for_ = "\x01";
};

}  // namespace cyxwiz::plot
