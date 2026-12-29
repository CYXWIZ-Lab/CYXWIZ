#pragma once

// "What the model sees" (TOFIX178 1.3e): one image through a graph's image
// steps with the code training runs. Decoded at the Resize size, then each
// fixed transform (done once with the images), then draws of the random
// transforms (done per batch), on the ArrayFire device. Normalize is left out
// so the pictures stay in 0..1.

#include "image_sheet.h"
#include "prepared_image_set.h"

#include <cyxwiz/image_augmentation.h>

#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

struct PreviewPicture {
    std::string title;               // "Center Crop 64 x 64", "Draw 1"
    std::string detail;              // "64 x 64, once", "flipped, rotated 7.5 degrees"
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;       // width * height * 4: the picture, or a sheet's first tile
    // An image that is neither grey nor RGB (TOFIX209): the first tile's
    // name and the further tiles, each a named grey channel.
    std::string first_name;
    std::vector<ImageSheetTile> more;
};

// A small source preview before transforms. Call on a worker with a trusted
// dataset path. An unreadable image has no pixels.
PreviewPicture ReadSourceThumbnail(const std::string& path, int longest);

struct ImagePipelinePreview {
    PreviewPicture decoded;          // at the Resize size
    std::vector<PreviewPicture> fixed;
    std::vector<std::string> random_ops;  // the per-batch transforms, in order
    std::vector<PreviewPicture> draws;    // empty when there are none
    std::string error;               // the image cannot be read, or a step fails
};

// Changes with the Resize or any image step: views that depend on them redo.
std::string ImageStepsKey(const PreparedImageSpec& spec, const image::ImageAugmentation& augmentation,
                          const std::vector<CvImageStep>& cv_steps);

// The preview's seed for an image: FNV-1a of its path, so a picture shows the
// same draws on every platform (std::hash differs between libraries).
uint32_t PreviewSeedOf(const std::string& path);

// A graph with no Resize (TOFIX137, owner decision 2026-12-09): an image is
// shown at its own size, its longest side at most `longest` px (never made
// larger), aspect kept. Zero size when the image's size is not known.
PreparedImageSpec OwnSizePreviewSpec(int width, int height, int longest = 256);

ImagePipelinePreview PreviewImagePipeline(const std::string& path, const PreparedImageSpec& spec,
                                          const image::ImageAugmentation& augmentation,
                                          const std::vector<CvImageStep>& cv_steps, int draws, uint32_t seed);

}  // namespace cyxwiz
