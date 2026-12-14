#include "image_batchers.h"

#include "graph_compiler.h"
#include "prepared_image_set.h"
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>

#include <stdexcept>
#include <utility>

namespace cyxwiz {

std::unique_ptr<ImageDatasetBatcher> MakeImageBatcher(const DataRegistry::ImageDatasetEntry& entry,
                                                      const TrainingConfiguration& run, int batch_size,
                                                      const SampleSplitSettings& split, std::function<bool()> stop,
                                                      std::shared_ptr<const LabelPolicy>* run_labels) {
    // The leading transforms that are the same every epoch and the OpenCV
    // steps are done once with the images (TOFIX178 1.3c, 1.3f); the rest run
    // on each batch.
    const auto transforms = SplitFixedImageTransforms(run.image_augmentation, run.image_cv_steps);
    size_t reported = 0;
    const auto prepared = PrepareImageSet(
        entry, PreparedImageSpecFrom(run.image_preprocessing), transforms.fixed, 0,
        [&](size_t done, size_t total) {
            if (done * 10 / total != reported * 10 / total || done == total) {
                reported = done;
                spdlog::info("Preparing images: {} of {} decoded", done, total);
            }
            return !(stop && stop());
        });
    if (!prepared.set)
        throw std::runtime_error("the images in '" + entry.folder_path + "' could not be prepared: " + prepared.error);
    if (prepared.from_cache)
        spdlog::info("Reading the {} prepared images from {}", prepared.set->Count(), prepared.set->Path().string());

    auto batcher = std::make_unique<ImageDatasetBatcher>(prepared.set, batch_size, split, run.shuffle,
                                                         static_cast<uint32_t>(run.dataloader_seed));
    batcher->SetDropLast(run.drop_last);
    batcher->SetImageTransforms(transforms.per_batch);
    // Left out before the split, as the compile counted: a Quality node's
    // rejects and the images the index found unreadable.
    std::vector<std::string> left_out = run.image_excluded_files;
    left_out.insert(left_out.end(), run.image_unreadable_files.begin(), run.image_unreadable_files.end());
    batcher->ExcludeFiles(left_out);
    // The run's label policy (the Train part's classes) and role transform:
    // the target form, Normalize.
    std::shared_ptr<const LabelPolicy> labels;
    if (run_labels) {
        if (!*run_labels)
            *run_labels = ItemLabelPolicy(run, batcher->ClassesOf(BatcherPhase::Train), batcher->ClassNames());
        labels = *run_labels;
    }
    batcher->SetRoleTransform(ItemRoleTransform(run, labels, batcher->ClassNames(), "image"));
    return batcher;
}

SampleSplitSettings ImageSplitOf(const TrainingConfiguration& run) {
    return {run.train_ratio, run.val_ratio, run.test_ratio, run.stratified, static_cast<uint32_t>(run.split_seed),
            run.dataset_roles.policy.shuffle};
}

TestRoleBuilder ImageTestRole(DataRegistry::ImageDatasetEntry training_images) {
    return [training_images](TrainingConfiguration& config, int batch_size, const TrainedRun* trained,
                             const std::function<bool()>& /*stopped*/) {
        // A Test image dataset wired to the Data Split is read whole, as the
        // run's test part; otherwise the split's test part of the training images.
        const DatasetSourceRef& wired = config.dataset_roles.test;
        const bool whole = wired.IsSupplied() && !wired.joined_to_training;
        DataRegistry::ImageDatasetEntry entry = training_images;
        if (whole) {
            const auto* found = DataRegistry::Instance().GetImageDatasetEntry(wired.dataset_name);
            if (!found) throw std::runtime_error("'" + wired.dataset_name + "' is wired as test but is not a loaded image dataset");
            entry = *found;
        }
        const SampleSplitSettings split = whole
            ? SampleSplitSettings{0.0f, 0.0f, 1.0f, false, static_cast<uint32_t>(config.split_seed)}
            : ImageSplitOf(config);
        // The run's label policy (its classes' names, the loss's balanced
        // weights): made from the Train part, as training made it; a wired
        // Test set has no Train part of its own and reads the trained run's,
        // or with none kept the training images' Train part's.
        std::shared_ptr<const LabelPolicy> labels;
        if (whole && trained) {
            labels = trained->labels;
        } else if (whole) {
            (void)MakeImageBatcher(training_images, config, batch_size, ImageSplitOf(config), {}, &labels);
        }
        auto batcher =
            MakeImageBatcher(entry, config, batch_size, split, {}, !whole || labels ? &labels : nullptr);
        batcher->SetPhase(BatcherPhase::Test);
        batcher->Reset();
        if (batcher->GetNumSamples() == 0)
            throw std::runtime_error("no test images: the Data Split's Test ratio is 0 and no Test Dataset is wired");
        spdlog::info("Run Test: {} test images of '{}'", batcher->GetNumSamples(), entry.folder_path);
        TestRoleBatcher role;
        role.labels = labels;
        role.class_names = entry.ShownClassNames();
        role.source_dataset = DataRegistry::ImageIndexName(whole ? wired.dataset_name : config.dataset_name);
        auto files = std::make_shared<std::vector<std::string>>(batcher->Files());
        role.row_file = [files](int64_t row) {
            return row >= 0 && static_cast<size_t>(row) < files->size() ? (*files)[static_cast<size_t>(row)]
                                                                         : std::string();
        };
        role.rows = std::move(batcher);
        return role;
    };
}

}  // namespace cyxwiz
