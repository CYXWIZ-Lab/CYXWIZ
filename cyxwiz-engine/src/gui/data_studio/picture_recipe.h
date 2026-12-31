#pragma once

// Prepare > Recipe for a graph that trains on images (TOFIX178 1.6): each step's
// picture on a sample image, and the draws of the steps done per batch. The
// steps are core/image_recipe_presentation's, the pictures
// core/image_pipeline_preview's, the code training runs.

#include "../../core/image_pipeline_preview.h"
#include "../../core/image_recipe_presentation.h"
#include "../ui_widgets.h"
#include "recipe_view.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class PictureRecipe : public RecipeKind {
public:
    PictureRecipe();
    ~PictureRecipe() override;
    PictureRecipe(const PictureRecipe&) = delete;
    PictureRecipe& operator=(const PictureRecipe&) = delete;

    bool Shows(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) const override;
    std::shared_ptr<const recipe::Steps> Steps(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) override;
    void Refresh(const TrainingConfiguration& config) override;
    void Restart() override { sample_ = 0; }
    std::string SampleText() const override;
    const char* NoSampleText() const override { return "The pictures show once the images are loaded and indexed."; }
    void NextSample() override { ++sample_; }
    ImVec2 PictureSize() const override;
    void Picture(const recipe::Row& row) override;
    void More(const recipe::Row& row, float right, float indent) override;

private:
    struct Previews;
    void ReleaseTextures();
    std::string SamplePath(const std::string& dataset) const;
    void Show(Previews previews, const image_recipe::View& view, const std::vector<std::pair<int, size_t>>& once_pictures);

    image_recipe::View view_;  // of this frame
    std::string path_;         // the sample's; empty: the images are not loaded
    size_t sample_ = 0;
    std::string preview_key_;
    uint64_t task_ = 0;
    std::vector<uint32_t> textures_;
    uint32_t decoded_ = 0;                                // the sample as the first step gets it
    std::map<int, uint32_t> row_texture_;                 // node -> its picture after the step
    // node -> the whole sheet when that picture is only its first tile (an
    // image that is neither grey nor RGB), and its height / width.
    std::map<int, std::vector<ui::SheetTile>> row_sheet_;
    std::map<uint32_t, float> sheet_aspect_;              // by a sheet's first texture
    std::map<int, std::vector<uint32_t>> row_draws_;      // per-batch node -> its draws
    std::shared_ptr<int> alive_ = std::make_shared<int>(0);
};

}  // namespace cyxwiz
