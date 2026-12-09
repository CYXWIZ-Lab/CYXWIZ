#pragma once

// A Plot node on images (TOFIX137, the mockup approved 2026-12-09): an image
// step's samples before and after it, or an image-folder Data Input's images
// a page at a time. The samples are rows of the Data Input's image index,
// picked by image_gallery::Build (a class, file order or a seeded shuffle,
// pages). Each goes through the graph's own image steps cut at the node
// (image_recipe::CutAt, then PreviewImagePipeline, the code Data Studio's
// Prepare runs) on the task system; its pictures show as they finish, and a
// graph edit only marks them out of date. UI thread only.

#include "../../core/image_gallery_presentation.h"
#include "../../core/image_pipeline_preview.h"
#include "../../core/image_recipe_presentation.h"
#include "../../core/plot/plot_model.h"
#include "plot_image_source.h"
#include "../data_studio/image_viewer_view.h"
#include "../image_thumbnails.h"
#include "../ui_widgets.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gui {
class NodeEditor;
}

namespace cyxwiz::plot {


class PlotImagesView {
public:
    PlotImagesView();
    ~PlotImagesView();
    PlotImagesView(const PlotImagesView&) = delete;
    PlotImagesView& operator=(const PlotImagesView&) = delete;

    void SetSource(const ImageSource& source);
    const ImageSource& Source() const { return source_; }
    // The canvas graph: its compile (the image steps) and node names.
    void SetEditor(const ::gui::NodeEditor* editor) { editor_ = editor; }

    // Opens a node's dialog (the Data Input: "Open Cats_Dogs Data").
    std::function<void(int node_id)> open_node;
    // Data Studio on the images: Prepare (true) or Explore > Images.
    std::function<void(const std::string& dataset, bool prepare)> open_data_studio;
    // Reads the node's data again (the lane: the list of images).
    std::function<void()> refresh_lane;

    // Each returns true when the settings in `spec` changed (the node saves them).
    // The window's header: "Images at <node>", what is shown, Other samples,
    // Refresh or Cancel, and the banners (not loaded, out of date, a failure).
    bool DrawHeader(PlotSpec& spec);
    bool DrawCentre(PlotSpec& spec);
    bool DrawSettings(PlotSpec& spec);
    // Reads the samples again now (Refresh).
    void Refresh();
    // Frees the pictures and stops a read (the window closed).
    void Release();

private:
    struct Job;
    // One sample's pictures: the picture entering the node and what it makes
    // (one picture, a sheet's channels, or the draws of a per-batch step).
    struct Shown {
        size_t row = 0;  // in rows_
        bool done = false;
        std::string error;
        PreviewPicture before;
        std::vector<PreviewPicture> after;
        std::vector<ui::SheetTile> before_tiles;               // the picture, then its further channels
        std::vector<std::vector<ui::SheetTile>> after_tiles;   // per picture after
    };
    // A picture after the node as drawn: one channel of a sheet, or a draw.
    struct Shot {
        ImTextureID texture = 0;
        std::string label;  // "after", "after · Draw 1 · R, G, B", "before · channel 4 · edges"
        int width = 0, height = 0;
    };
    static std::vector<Shot> AfterShots(const Shown& s);
    // The graph's steps through the plotted node, from the live compile.
    struct Steps {
        bool ready = false;
        std::string message;      // why not
        image_recipe::View view;
        image_recipe::StepCut cut;
        bool has_resize = false;
        PreparedImageSpec resize;
        std::string key;          // changes with the steps through the node
    };

    void Update(const PlotSpec& spec);
    void ReadIndex();
    Steps CurrentSteps() const;
    image_gallery::Input PickInput(const PlotSpec& spec) const;
    const image_gallery::View& Picked(const PlotSpec& spec);
    void Start(const Steps& steps);
    void Collect();
    void ReleasePictures();
    std::vector<ui::SheetTile> Upload(const PreviewPicture& picture);

    void DrawStrip();
    void DrawPairs(const PlotSpec& spec);
    void DrawPairDetail(const PlotSpec& spec);
    bool DrawGallery(PlotSpec& spec);
    void DrawGalleryDetail();
    std::string PythonScript() const;

    int Samples(const PlotSpec& spec) const;
    int PictureSize(const PlotSpec& spec) const;
    int PerPage(const PlotSpec& spec) const;
    int TileSize(const PlotSpec& spec) const;
    bool RandomOrder(const PlotSpec& spec) const;

    ImageSource source_;
    const ::gui::NodeEditor* editor_ = nullptr;
    int updated_frame_ = -1;

    // The Data Input's images (its index) and the picked ones.
    const void* index_seen_ = nullptr;
    image_gallery::Input rows_;  // rows and class names; the pick's settings are set per use
    image_gallery::View picked_;
    std::string picked_key_;
    uint64_t rows_generation_ = 0;

    // Before and after: the steps and the samples read.
    Steps steps_;
    std::vector<Shown> shown_;
    std::vector<uint32_t> textures_;
    std::shared_ptr<Job> job_;
    uint64_t task_ = 0;
    std::string wanted_key_;      // the samples asked for (their rows, the node)
    std::string read_key_;        // the samples shown
    std::string read_steps_key_;  // the steps they went through
    bool refresh_ = false;        // Refresh asked: read when the running one ends
    std::string index_read_at_;     // the images' list read (gallery)
    std::string pictures_read_at_;  // the samples shown read (before and after)
    std::string pending_steps_key_; // the steps last seen, and since when
    double steps_changed_at_ = 0.0;
    std::string reading_text_;    // "Reading 8 images through Resize 64 and Image Edges..."
    long long open_sample_ = -1;  // the pair shown full size (in shown_)

    // Gallery.
    std::unique_ptr<::gui::ImageThumbnails> thumbs_;  // while the gallery shows
    std::unique_ptr<ImageViewerView> viewer_;  // while an image shows full size
    long long open_row_ = -1;     // the image shown full size (in rows_)

    std::shared_ptr<int> alive_ = std::make_shared<int>(0);
};

}  // namespace cyxwiz::plot
