#pragma once

// The pictures of a batch from a prepared set (prepared_image_set.h): these rows
// of it as float [0, 1] on the device, changed by the run's image steps and
// scaled by its Normalize. One piece for a set of pictures (the image batcher)
// and for a column of a table that names picture files (picture_reader.h), so
// the same files give the same batches by either way.

#include "prepared_image_set.h"

#include <cyxwiz/image_augmentation.h>
#include <cyxwiz/tensor.h>

#include <cstdint>
#include <memory>
#include <random>
#include <span>

namespace cyxwiz {

struct RoleTransform;
// No ArrayFire header here: it brings windows.h, whose LoadImage macro renames
// ImageUtils::LoadImage.
struct ResidentImages;

class PreparedImageRows {
public:
    // `user`: what the copies to the device and the log are named by; a literal,
    // kept as a pointer. Null `images`: no rows, until SetImages.
    PreparedImageRows(std::shared_ptr<const PreparedImageSet> images, const char* user);
    ~PreparedImageRows();
    void SetImages(std::shared_ptr<const PreparedImageSet> images);
    // What the images of a set that SetImages gives later will be.
    void SetDecoded(const image::ImageShape& decoded);
    const PreparedImageSet* Images() const { return images_.get(); }

    // The steps done on each batch: the changes and the batch mix, which are
    // random ones of a Train batch, then Normalize.
    void SetTransforms(const image::ImageAugmentation& per_batch);
    void SetNormalize(const RoleTransform& transform);
    const image::ImageAugmentation& Plan() const { return plan_; }

    image::ImageShape Decoded() const { return decoded_; }  // as the set holds them
    image::ImageShape Shape() const { return shape_; }      // as the model receives them

    // Puts the whole set on the calling thread's device when it fits the budget
    // that all sets there share, one copy for all who read it; once, before the
    // first rows are read.
    void KeepOnDevice();
    bool OnDevice() const { return resident_ != nullptr; }

    // The rows, one after another, [n, Shape().Size()]; a mix mixes `labels`,
    // one-hot rows, alike.
    Tensor Read(std::span<const uint32_t> rows, bool training, std::mt19937& draws, Tensor* labels = nullptr) const;
    // A Train batch's rows where each random step draws from a generator of its
    // own, begun from `batch` (any numbers that name the batch), the kind of the
    // step and which of that kind it is: two sets of steps that flip and crop
    // do so alike, whatever other steps either has. Nothing to pass over.
    Tensor ReadStepByStep(std::span<const uint32_t> rows, std::span<const uint32_t> batch) const;
    // What a Train batch of `rows` rows without labels draws, drawn and left.
    void PassOver(size_t rows, std::mt19937& draws) const;

private:
    Tensor Gather(std::span<const uint32_t> rows) const;

    std::shared_ptr<const PreparedImageSet> images_;
    const char* user_;
    image::ImageAugmentation plan_;  // empty: the rows as the set holds them
    image::ImageShape decoded_, shape_;
    std::shared_ptr<const ResidentImages> resident_;  // the whole set on the device when it fits
    bool tried_ = false;
};

}  // namespace cyxwiz
