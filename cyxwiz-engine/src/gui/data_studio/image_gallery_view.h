#pragma once

// Images in Explore > Samples (TOFIX178 1.3e): thumbnails from the image index
// table, what the graph's image steps make of the picked one, and the viewer
// (image_viewer_view). samples_view draws the page around them;
// core/image_gallery_presentation says what an image has to show. The Data
// Input dialog's Preview draws the first images as a strip.

#include "../../core/image_gallery_presentation.h"
#include "../../core/image_pipeline_preview.h"
#include "../image_thumbnails.h"
#include "../ui_widgets.h"
#include "image_viewer_view.h"
#include "samples_view.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class LiveGraphCompile;

class ImageGalleryView : public SampleKind {
public:
    ImageGalleryView();
    ~ImageGalleryView() override;
    // The canvas graph's compile: its split, and "What the model sees" runs
    // its image steps.
    void SetLiveCompile(const LiveGraphCompile* live_compile) { live_compile_ = live_compile; }

    bool Shows(const std::string& dataset) const override;
    void SetDataset(const std::string& dataset) override;
    uint64_t Refresh() override;
    const samples::Source* Source() const override { return index_seen_ ? &pictures_ : nullptr; }
    void RenderWaiting() override;
    void RenderTileOptions(const std::function<void(float width)>& next) override;
    bool Tile(size_t row, const ImVec2& size, const SampleTileText& text, bool selected, bool* opened) override;
    ImVec2 ListPictureSize() const override;
    bool ListPicture(size_t row, const ImVec2& size) override;
    void RenderPreview(size_t row, float width) override;
    void RenderUnderGrid(size_t row) override;
    float ViewerControlsWidth() const override { return 330.0f; }
    void RenderViewerControls() override { viewer_.RenderZoomControls(); }
    void RenderViewer(size_t row, const samples::Facts& detail, float strip_height, const std::function<void()>& strip) override;
    ImVec2 StripTileSize() const override;

    // The first `count` images as a strip (the Data Input dialog's Preview).
    void RenderStrip(size_t count);

private:
    // Runs the graph's image steps on the picked image (once per image and
    // graph); RenderPipeline draws them.
    void UpdatePipeline(const image_gallery::Row& row);
    void RenderPipeline(const image_gallery::Row& row);
    ImageViewerView::ModelPicture ModelPicture() const;
    void ReleasePipeline();

    std::string dataset_;
    image_gallery::Pictures pictures_;
    uint64_t generation_ = 0;              // counts the sets of pictures made
    const void* index_seen_ = nullptr;
    std::string parts_key_;                // what the parts of pictures_ were made from
    gui::ImageThumbnails tiles_;
    gui::ImageThumbnails preview_;
    ImageViewerView viewer_;
    bool fill_ = true;                     // fill the tile (crop) or fit the whole image
    bool model_sees_open_ = false;
    samples::View strip_;                  // RenderStrip's, of the pictures of strip_generation_
    uint64_t strip_generation_ = 0;

    const LiveGraphCompile* live_compile_ = nullptr;
    std::string pipeline_key_;            // the image + the graph's steps it was run for
    uint64_t pipeline_task_ = 0;
    ImagePipelinePreview pipeline_;
    std::vector<uint32_t> pipeline_textures_;  // decoded, fixed..., draws...
    // The same order: a picture's further channel tiles (empty for grey and RGB).
    std::vector<std::vector<ui::SheetTile>> pipeline_sheets_;
    std::shared_ptr<int> alive_ = std::make_shared<int>(0);
};

}  // namespace cyxwiz
