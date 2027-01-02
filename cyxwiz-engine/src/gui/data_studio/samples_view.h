#pragma once

// Explore > Samples (TOFIX178 1.3e): the samples of a set from its index, one
// page for every type of data that has a preview: a grid that fills the panel,
// a list, or one sample in the viewer, filtered by the category columns, the
// checks and a search, sorted, by page, with the picked one's facts. Draws
// core/sample_gallery_presentation. What a type draws itself is behind
// SampleKind: image_gallery_view for images, sound_gallery_view for
// recordings.

#include "../../core/image_index_service.h"  // ImageIndexStatus
#include "../../core/sample_gallery_presentation.h"

#include <imgui.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace cyxwiz {

class LeaveOutAction;

// What a tile says over its picture (each may be null or empty).
struct SampleTileText {
    const std::string* tag = nullptr;   // its first category
    const std::string* name = nullptr;  // the file's name
    const std::string* size = nullptr;  // "500 x 370", "0.48 s"
    const std::string* flag = nullptr;  // what was found
};

class SampleKind {
public:
    virtual ~SampleKind() = default;

    // Whether the loaded set `dataset` is of this type.
    virtual bool Shows(const std::string& dataset) const = 0;
    virtual void SetDataset(const std::string& dataset) = 0;
    // Once a frame, before anything is drawn. The number changes when the
    // samples do.
    virtual uint64_t Refresh() = 0;
    // Null while there is no index: RenderWaiting says where it is.
    virtual const samples::Source* Source() const = 0;
    virtual void RenderWaiting() = 0;
    // The page is no longer shown, or shows another set.
    virtual void Leave() {}

    // A tile's height for its width.
    virtual float TileHeight(float width) const { return width; }
    // This type's own choices in the grid's toolbar; `next` places an item of
    // a width beside the last one, or on the next line.
    virtual void RenderTileOptions(const std::function<void(float width)>& /*next*/) {}
    // True when clicked; `opened` on a double click.
    virtual bool Tile(size_t row, const ImVec2& size, const SampleTileText& text, bool selected, bool* opened) = 0;
    // The first column of the list, over the row's own click; true when it picks the row too.
    virtual ImVec2 ListPictureSize() const = 0;
    virtual bool ListPicture(size_t row, const ImVec2& size) = 0;
    // The top of the picked sample's facts beside the grid and the list.
    virtual void RenderPreview(size_t row, float width) = 0;
    // Under the grid, about the picked sample.
    virtual void RenderUnderGrid(size_t /*row*/) {}

    // The viewer's own controls, right aligned in the toolbar.
    virtual float ViewerControlsWidth() const = 0;
    virtual void RenderViewerControls() = 0;
    // The sample as large as the room allows; `strip` draws its neighbours,
    // `strip_height` px high.
    virtual void RenderViewer(size_t row, const samples::Facts& detail, float strip_height,
                              const std::function<void()>& strip) = 0;
    virtual ImVec2 StripTileSize() const = 0;

    // What the space bar does with the picked sample; null: nothing.
    virtual const char* SpaceHint() const { return nullptr; }
    virtual void PressSpace(size_t /*row*/) {}
};

// A set whose index is not there: how far it is, with `stop` as a button when
// given, or why there is none, and `build` as a button. `many`: "images".
void RenderIndexWaiting(const char* many, const ImageIndexStatus& status, const std::function<void()>& build,
                        const std::function<void()>& stop = {});

class SamplesView {
public:
    // `leave_out` outlives the page.
    explicit SamplesView(LeaveOutAction& leave_out) : leave_out_(leave_out) {}
    ~SamplesView() { Leave(); }
    // A type of data the page can show.
    void Add(std::unique_ptr<SampleKind> kind) { kinds_.push_back(std::move(kind)); }

    bool CanShow(const std::string& dataset) const { return KindOf(dataset) != nullptr; }
    void SetDataset(const std::string& dataset);
    // Only the samples a check found (Profile's "Listen", "Show").
    void ShowCheck(const std::string& check);
    void Render();
    // Call when the page is not drawn: what plays stops.
    void Leave() {
        if (kind_) kind_->Leave();
    }

    // "Open the index table" (Data Studio shows it in Query).
    std::function<void(const std::string& index_table)> on_open_index;

private:
    enum class Layout { List, Grid, Viewer };

    SampleKind* KindOf(const std::string& dataset) const;
    // The view of input_, built again only when the samples, the filter, the
    // sort, the page or the pick changed (Build passes over every row).
    const samples::View& CurrentView();
    void RenderToolbar(const samples::View& view);
    void RenderFilters(const samples::View& view);
    void RenderGrid(const samples::View& view, float width, float height);
    void RenderList(const samples::View& view, float width, float height);
    void RenderDetails(const samples::View& view, float width);
    void RenderViewer(const samples::View& view);
    void HandleKeys(const samples::View& view);
    void Pick(const samples::View& view, long long row);
    void Open(Layout from);
    void SetPick(const std::string& category, const std::string& value);
    // A click on a sample: with Ctrl it joins those picked, or leaves them.
    void Click(size_t row);
    bool Picked(const samples::View& view, size_t row) const {
        return static_cast<long long>(row) == view.selected || with_.contains(static_cast<uint32_t>(row));
    }
    void RenderLeaveOut(const samples::View& view, size_t row);

    LeaveOutAction& leave_out_;
    std::vector<std::unique_ptr<SampleKind>> kinds_;
    SampleKind* kind_ = nullptr;
    std::string dataset_;
    samples::Input input_;
    std::set<uint32_t> with_;              // picked beside input_.selected (Ctrl)
    samples::View view_;
    std::string view_key_;       // the rows of view_
    struct Turned {              // and what is shown of them
        size_t page = 0, per_page = 0;
        long long selected = -1;
        bool operator==(const Turned&) const = default;
    } turned_;
    uint64_t samples_seen_ = 0;
    char search_[128] = {};
    bool sorted_by_header_ = false;        // the list's, not the toolbar's Sort

    Layout layout_ = Layout::Grid;
    Layout before_viewer_ = Layout::Grid;  // Esc in the viewer goes back to it
    int tile_ = 128;                       // px
    bool show_tag_ = true, show_name_ = false, show_size_ = false, show_flags_ = true;
    int columns_ = 1;                      // grid columns last frame (Up / Down move a row)
};

}  // namespace cyxwiz
