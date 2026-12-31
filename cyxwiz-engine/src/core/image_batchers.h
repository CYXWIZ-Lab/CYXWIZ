#pragma once

// The image batchers of a compiled graph (TOFIX178 1.5): training's train /
// validation / test parts and Run Test's test part are made here, the same
// way - the images prepared once with the graph's fixed steps, then the
// per-batch steps, Normalize and the label form on the device.

#include "data_registry.h"
#include "graph_compiler.h"
#include "image_dataset_batcher.h"
#include "sample_split.h"
#include "training_recipe.h"

#include <functional>
#include <memory>

namespace cyxwiz {

// `stop`: polled while the images are decoded (true stops). `run_labels`:
// null: no label policy; pointing at null: the run's policy is made from
// this batcher's Train part (ItemLabelPolicy) and stored there; pointing at a
// policy: that policy (a wired Validation / Test set reads the Train part's,
// Run Test's wired Test set the trained run's). The batcher gets the
// run's role transform (ItemRoleTransform). Throws when the images cannot be
// prepared, the run's loss cannot read their labels (a continuous loss on
// class names, owner Q18) or the policy cannot be made.
std::unique_ptr<ImageDatasetBatcher> MakeImageBatcher(const DataRegistry::ImageDatasetEntry& entry,
                                                      const TrainingConfiguration& run, int batch_size,
                                                      const SampleSplitSettings& split,
                                                      std::function<bool()> stop = {},
                                                      std::shared_ptr<const LabelPolicy>* run_labels = nullptr);

// The graph's Data Split settings for the training images, the same as for its
// recordings (a wired role's share is already 0: the compiler gave it to train).
inline SampleSplitSettings ImageSplitOf(const TrainingConfiguration& run) { return AudioTrainingSplit(run); }
// The files left out before the split, as the compile counted: what a Quality
// Analyzer and the Row Filters leave out, and the images the index found
// unreadable.
std::vector<std::string> LeftOutImages(const TrainingConfiguration& run);

// The image recipe's test role (Run Test): the Data Split's test part of the
// training images, or all of a Test image dataset wired to the Data Split,
// labelled with the dataset's class names; row ids are image numbers of the
// dataset's index table. Its label policy is made from the training images'
// Train part, as training made it; a wired Test set reads the trained run's
// (with none kept, the one made from the training images' Train part).
TestRoleBuilder ImageTestRole(DataRegistry::ImageDatasetEntry training_images);

}  // namespace cyxwiz
