#pragma once

#include "dataset_batcher.h"
#include "sample_split.h"
#include "split_row_order.h"
#include "prepared_image_set.h"
#include <cyxwiz/image_augmentation.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <optional>
#include <span>
#include <vector>
#include <random>

namespace cyxwiz {


// Batches of an image Data Input from its prepared image set (TOFIX178 1.3b):
// the images were decoded once (PrepareImageSet); a batch gathers its uint8
// rows, uploads them once and turns them into float [0, 1] on the device,
// then the compiled image transforms and Normalize run there. When the whole
// set fits the device budget it is uploaded once and a batch is a lookup on
// the device. The images split once into train, validation and test
// (SplitImages, TOFIX178 1.5); the phase picks the part a pass reads.
class ImageDatasetBatcher : public IBatcher {
public:
    ~ImageDatasetBatcher() override;
    // `shuffle` / `shuffle_seed`: the order of the train batches each epoch;
    // the split has its own seed, so the batch order never moves an image
    // between parts.
    ImageDatasetBatcher(std::shared_ptr<const PreparedImageSet> images,
                        int batch_size,
                        const SampleSplitSettings& split = {},
                        bool shuffle = true,
                        uint32_t shuffle_seed = 42);

    Batch GetNextBatch() override;
    void Reset() override;
    // The next Train Reset orders the epoch from `seed` alone (the epoch's
    // seed from the executor), so a resumed run replays its order (TOFIX228
    // 1.6, ORA-28: the order followed how many Resets had run).
    bool BeginEpoch(uint64_t seed) override {
        order_.SetEpochSeed(seed);
        Reset();
        return true;
    }
    bool IsEpochComplete() const override { return order_.Complete(); }
    size_t GetNumBatches() const override { return order_.Batches(); }
    // The images of the current phase's part.
    size_t GetNumSamples() const override { return order_.RowsRead(order_.Phase()); }

    // The role transform: the target form (images' classes as int class
    // indices, one-hot rows, or their numbers for a continuous loss) and
    // Normalize (a mean and std, or one pair per channel, TOFIX178 1.4).
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return targets_ ? &*targets_ : nullptr; }
    void SetFlatten(bool flatten) override;
    void SetDropLast(bool drop_last) override { order_.SetDropLast(drop_last); }
    // The run's Data Loader (SplitRowOrder::SetLoader): an image's class is its
    // label, and all are of one size: Count by Length changes nothing.
    void SetLoader(const RowOrderSettings& settings);
    // Batches are made ahead of the step that reads them: each is worked out
    // when it is made, not when the model first asks for its values.
    void SetReadAhead(bool ahead) { read_ahead_ = ahead; }
    void SetPhase(BatcherPhase phase) override { order_.SetPhase(phase); }
    // The compiled image transforms and batch mix (TOFIX140). They and
    // Normalize run on the ArrayFire device on each whole batch; random ones
    // and the mix on Train batches only.
    void SetImageTransforms(const image::ImageAugmentation& compiled);
    // Leaves these files out (the Quality Analyzer's rejects) and splits the
    // rest again, as if the dataset never had them.
    void ExcludeFiles(const std::vector<std::string>& files);

    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    std::optional<std::vector<size_t>> PhaseItems() const override { return Part(order_.Phase()); }
    size_t SourceSampleCount() const override;
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override;
    std::string SourceSampleName(size_t index) const override;
    std::optional<std::vector<size_t>> TrainSourceItems() const override { return Part(BatcherPhase::Train); }
    // From the prepared images (Resize and the fixed steps done), as Data
    // Studio's Channel statistics measure them; nullopt when image steps run
    // on each batch.
    std::optional<TrainChannelMoments> MeasureTrainChannels() const override;
    std::string SourceItemWord() const override { return "images"; }
    // The prepared set's class names, in class order.
    std::vector<std::string> ClassNames() const override;

    // The images in a part (Train, Val or Test), whatever the current phase.
    size_t SamplesIn(BatcherPhase phase) const { return Part(phase).size(); }
    // The class of each image of a part, in set order (the run's label
    // policy counts the Train part's: ItemLabelPolicy).
    std::vector<int> ClassesOf(BatcherPhase phase) const;
    // The image numbers of a part, in set order (row ids of the prepared set).
    const std::vector<size_t>& Part(BatcherPhase phase) const { return order_.Part(phase); }
    const std::vector<size_t>& DecodeFailures() const { return decode_failures_; }
    // Each image's file, by image number (a batch's row ids).
    const std::vector<std::string>& Files() const;
    // A lookup by original row ID, independent of the batcher and mapped pixels.
    std::function<std::string(int64_t)> RowFileLookup() const;
    // True once the whole set is on the device (from the first batch on).
    bool ImagesOnDevice() const { return resident_on_; }

private:
    // The three parts of these image numbers (SplitImages).
    void Split(const std::vector<size_t>& usable);
    Batch AssembleBatch(std::span<const uint32_t> indices, bool train);
    // The batch's images as float rows [n, H * W * 3] in [0, 1] on the device.
    Tensor GatherRows(std::span<const uint32_t> indices);

    std::shared_ptr<const PreparedImageSet> images_;
    SampleSplitSettings split_;
    std::vector<size_t> decode_failures_;

    SplitRowOrder order_;  // the three parts and the order a pass reads one in
    bool read_ahead_ = false;
    bool flatten_ = false;  // output [batch, H, W, C] — let graph's Flatten node handle it

    // Transforms, then Normalize, on the device; empty = rows as decoded.
    image::ImageAugmentation augmentation_;
    std::mt19937 augmentation_rng_;

    // The role transform's targets (unset: no transform yet).
    std::optional<RoleTransform> targets_;

    std::optional<uint32_t> augmentation_seed_;

    // The decoded [H, W, 3] image and the sample the model receives.
    image::ImageShape decoded_shape_;
    image::ImageShape sample_shape_;

    // The whole set on the device when it fits (no ArrayFire header here:
    // it brings windows.h, whose LoadImage macro renames ImageUtils::LoadImage).
    struct Resident;
    std::unique_ptr<Resident> resident_;
    bool resident_on_ = false;
    bool resident_tried_ = false;
};

} // namespace cyxwiz
