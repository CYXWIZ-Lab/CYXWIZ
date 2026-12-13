#include "media_training_recipe.h"

#include "audio_dataset_batcher.h"
#include "image_batchers.h"
#include "image_dataset_batcher.h"
#include "training_batcher_setup.h"

#include <cyxwiz/error_codes.h>
#include <spdlog/spdlog.h>

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

// The audio dataset wired to the Data Split as `part` (validation / test), as
// training and Run Test read it: a loaded audio dataset whose classes are the
// training dataset's, in the same order, or the model's outputs would not
// line up. Empty with the reason in `error` otherwise.
std::optional<DataRegistry::AudioDatasetEntry> WiredAudioEntry(const DatasetSourceRef& role, const std::string& part,
                                                               const DataRegistry::AudioDatasetEntry& training,
                                                               std::string& error) {
    const auto* entry = DataRegistry::Instance().GetAudioDatasetEntry(role.dataset_name);
    if (!entry) {
        error = "'" + role.dataset_name + "' is wired as " + part + " but is not a loaded audio dataset";
        return std::nullopt;
    }
    if (!entry->class_names.empty() && !training.class_names.empty() && entry->class_names != training.class_names) {
        error = "'" + role.dataset_name + "' (wired as " + part +
                ") has other classes than the training dataset; they must be the same, in the same order";
        return std::nullopt;
    }
    return *entry;
}

}  // namespace

TrainingRecipe ImageTrainingRecipe(DataRegistry::ImageDatasetEntry image_entry) {
    return MakeTrainingRecipe(
        "Training Model (Image)", "Training from Image Dataset",
        [image_entry](TrainingConfiguration config, int, std::string& error) -> std::unique_ptr<TrainingExecutor> {
            // A Validation or Test image dataset wired to the Data Split (TOFIX178
            // 1.5): read in full as that part, through the same image steps.
            std::optional<DataRegistry::ImageDatasetEntry> dev_entry, test_entry;
            for (auto [role, entry] : {std::pair{&config.dataset_roles.dev, &dev_entry},
                                       std::pair{&config.dataset_roles.test, &test_entry}}) {
                if (!role->IsSupplied() || role->joined_to_training) continue;
                const auto* found = DataRegistry::Instance().GetImageDatasetEntry(role->dataset_name);
                if (!found) {
                    error = "'" + role->dataset_name + "' is wired as " +
                            (role == &config.dataset_roles.dev ? "validation" : "test") +
                            " but is not a loaded image dataset";
                    return nullptr;
                }
                *entry = *found;
            }

            // On the training thread: the images decoded once at the graph's
            // Resize size and mode (from the project's cache/images when they
            // were before; TOFIX178 1.3b), then the batcher gathers from them and
            // runs the image transforms and Normalize on the device. A Stop stops
            // the decoding.
            auto stop_requested = std::make_shared<std::function<bool()>>();
            RoleBatcherFactory factory = [image_entry, dev_entry, test_entry, stop_requested](
                                                 const TrainingConfiguration& run, int run_batch_size) {
                const auto stop = [stop_requested] { return *stop_requested && (*stop_requested)(); };
                // The run's label policy, made from the training images' Train
                // part (the loss's balanced class weights, the class names) and
                // read by a wired Validation / Test set.
                std::shared_ptr<const LabelPolicy> labels;
                const auto make_batcher = [&](const DataRegistry::ImageDatasetEntry& entry,
                                              const SampleSplitSettings& split) {
                    return std::shared_ptr<ImageDatasetBatcher>(
                        MakeImageBatcher(entry, run, run_batch_size, split, stop, labels ? &labels : nullptr));
                };
                // The Data Split's shares (a wired role's share is 0: the compiler
                // gave it to train) and its seed, by class when stratified.
                const SampleSplitSettings split = ImageSplitOf(run);
                auto batcher = std::shared_ptr<ImageDatasetBatcher>(
                    MakeImageBatcher(image_entry, run, run_batch_size, split, stop, &labels));
                if (batcher->SamplesIn(BatcherPhase::Train) == 0)
                    throw std::runtime_error("the image dataset has no images to train on");

                // The compiler set input_shape [H, W, C] from the same Resize size
                // and transforms (ApplyImageInputShape), so the model and the
                // batches agree.
                spdlog::info("TrainingManager: Image dataset {} train / {} validation / {} test images, "
                             "input_size={}, {} image steps, split seed={}",
                             batcher->SamplesIn(BatcherPhase::Train), batcher->SamplesIn(BatcherPhase::Val),
                             batcher->SamplesIn(BatcherPhase::Test), run.input_size,
                             run.image_augmentation.ops.size() + run.image_cv_steps.size(), run.split_seed);

                // One batcher, three parts by phase; a wired role reads its own set.
                RoleBatchers batchers;
                batchers.labels = labels;
                batchers.train = batcher;
                if (dev_entry) {
                    batchers.dev = make_batcher(*dev_entry, SampleSplitSettings{0.0f, 1.0f, 0.0f, false, split.seed});
                } else if (batcher->SamplesIn(BatcherPhase::Val) > 0) {
                    batchers.dev = batcher;
                }
                if (test_entry) {
                    batchers.test = make_batcher(*test_entry, SampleSplitSettings{0.0f, 0.0f, 1.0f, false, split.seed});
                } else if (batcher->SamplesIn(BatcherPhase::Test) > 0) {
                    batchers.test = batcher;
                }
                return batchers;
            };

            auto executor = std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::RolesFrom(std::move(factory)));
            *stop_requested = [run = executor.get()] { return run->StopRequested(); };
            return executor;
        },
        ImageTestRole(image_entry));
}

TrainingRecipe AudioTrainingRecipe(DataRegistry::AudioDatasetEntry audio_entry) {
    return MakeTrainingRecipe(
        "Training Model (Audio)", "Training from Audio Dataset",
        [audio_entry](TrainingConfiguration config, int batch_size,
                      std::string& error) -> std::unique_ptr<TrainingExecutor> {
            if (!config.audio_preprocessing.has_feature_node) {
                error = std::string("[") + errors::Compiler::AudioFeaturesMissing + "] " + kAudioFeaturesMissingMessage;
                return nullptr;
            }

            // AudioDatasetBatcher loads with the entry's settings, extracts the
            // features config.audio_preprocessing describes (Spectrogram /
            // MelSpectrogram / MFCC / AudioAugmentation nodes) and probes a
            // sample for the actual feature shape.
            // The run's label policy, made from the clips' Train part (the
            // loss's balanced class weights, the class names) and read by a
            // wired Validation / Test set; the role transform refuses a loss
            // that cannot read the clips' labels.
            std::shared_ptr<const LabelPolicy> labels;
            std::shared_ptr<AudioDatasetBatcher> batcher;
            try {
                batcher = MakeAudioTrainingBatcher(audio_entry, config, batch_size, AudioTrainingSplit(config), &labels);
            } catch (const std::exception& e) {
                error = e.what();
                return nullptr;
            }
            if (batcher->GetNumSamples() == 0) {
                error = "the Data Split leaves no recordings to train on";
                return nullptr;
            }

            // input_size is feature_rows x feature_cols (the flattened feature
            // map): the model's first Dense layer sees this many features.
            ApplyAudioInputShape(*batcher, config);

            spdlog::info("TrainingManager: Audio dataset {} train / {} validation / {} test clips, input_size={} "
                         "({}x{}), num_workers={}, split seed={}", batcher->SamplesIn(BatcherPhase::Train),
                         batcher->SamplesIn(BatcherPhase::Val), batcher->SamplesIn(BatcherPhase::Test),
                         config.input_size, batcher->GetFeatureRows(), batcher->GetFeatureCols(), config.num_workers,
                         config.split_seed);

            // A Validation or Test audio dataset wired to the Data Split (the
            // compiler gave its share to train): read whole as that part, with
            // the same features. Its classes must be the training set's
            // (WiredAudioEntry) and its features the same shape, or the model's
            // inputs and outputs would not line up.
            std::shared_ptr<AudioDatasetBatcher> wired_dev, wired_test;
            for (auto [role, wired] : {std::pair{&config.dataset_roles.dev, &wired_dev},
                                       std::pair{&config.dataset_roles.test, &wired_test}}) {
                if (!role->IsSupplied() || role->joined_to_training) continue;
                const bool dev = role == &config.dataset_roles.dev;
                const std::string part = dev ? "validation" : "test";
                const auto entry = WiredAudioEntry(*role, part, audio_entry, error);
                if (!entry) return nullptr;
                std::shared_ptr<AudioDatasetBatcher> set;
                try {
                    set = MakeAudioTrainingBatcher(*entry, config, batch_size,
                                                   SampleSplitSettings{0.0f, dev ? 1.0f : 0.0f, dev ? 0.0f : 1.0f, false,
                                                                       static_cast<uint32_t>(config.split_seed)},
                                                   labels ? &labels : nullptr);
                } catch (const std::exception& e) {
                    error = "'" + role->dataset_name + "' (wired as " + part + "): " + e.what();
                    return nullptr;
                }
                if (set->SamplesIn(dev ? BatcherPhase::Val : BatcherPhase::Test) == 0) {
                    error = "'" + role->dataset_name + "' (wired as " + part + ") has no clips";
                    return nullptr;
                }
                if (set->GetFeatureRows() != batcher->GetFeatureRows() ||
                    set->GetFeatureCols() != batcher->GetFeatureCols()) {
                    error = "'" + role->dataset_name + "' (wired as " + part + ") gives " +
                            std::to_string(set->GetFeatureRows()) + "x" + std::to_string(set->GetFeatureCols()) +
                            " features, the training dataset " + std::to_string(batcher->GetFeatureRows()) + "x" +
                            std::to_string(batcher->GetFeatureCols()) +
                            "; load it with the same sample rate and duration";
                    return nullptr;
                }
                spdlog::info("TrainingManager: '{}' is the {} part: {} clips", role->dataset_name, part,
                             set->SamplesIn(dev ? BatcherPhase::Val : BatcherPhase::Test));
                *wired = std::move(set);
            }

            // One batcher, three parts by phase (the held-out test runs at the
            // end); a wired role reads its own set.
            RoleBatchers batchers;
            batchers.labels = labels;
            batchers.train = batcher;
            if (wired_dev) batchers.dev = wired_dev;
            else if (batcher->SamplesIn(BatcherPhase::Val) > 0) batchers.dev = batcher;
            if (wired_test) batchers.test = wired_test;
            else if (batcher->SamplesIn(BatcherPhase::Test) > 0) batchers.test = batcher;
            return std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::Roles(std::move(batchers)));
        },
        // Run Test (TOFIX242 2.3e): the split's test clips, or a Test audio
        // dataset wired to the Data Split read whole, with the run's features.
        // Its label policy is made from the Train part, as training made it; a
        // wired Test set reads the trained run's (with none kept, the one made
        // from the training clips' Train part).
        [audio_entry](TrainingConfiguration& config, int batch_size, const TrainedRun* trained) {
            if (!config.audio_preprocessing.has_feature_node)
                throw std::runtime_error(std::string("[") + errors::Compiler::AudioFeaturesMissing + "] " +
                                         kAudioFeaturesMissingMessage);
            const DatasetSourceRef& wired = config.dataset_roles.test;
            const bool whole = wired.IsSupplied() && !wired.joined_to_training;
            DataRegistry::AudioDatasetEntry entry = audio_entry;
            if (whole) {
                // Checked as training checks it: other classes are refused.
                std::string error;
                const auto found = WiredAudioEntry(wired, "test", audio_entry, error);
                if (!found) throw std::runtime_error(error);
                entry = *found;
            }
            const SampleSplitSettings split =
                whole ? SampleSplitSettings{0.0f, 0.0f, 1.0f, false, static_cast<uint32_t>(config.split_seed)}
                      : AudioTrainingSplit(config);
            std::shared_ptr<const LabelPolicy> labels;
            if (whole && trained) {
                labels = trained->labels;
            } else if (whole) {
                (void)MakeAudioTrainingBatcher(audio_entry, config, batch_size, AudioTrainingSplit(config), &labels);
            }
            auto batcher = MakeAudioTrainingBatcher(entry, config, batch_size, split, !whole || labels ? &labels : nullptr);
            // The test part's clips (GetNumSamples counts the current phase's,
            // Train's until SetPhase below): a wired set holds them all.
            if (batcher->SamplesIn(BatcherPhase::Test) == 0) {
                std::string error = whole ? "'" + wired.dataset_name + "' (wired as test) has no clips"
                                          : "no test clips: the Data Split's Test ratio is 0 and no Test Dataset is wired";
                throw std::runtime_error(error);
            }
            ApplyAudioInputShape(*batcher, config);
            batcher->SetPhase(BatcherPhase::Test);
            batcher->Reset();
            TestRoleBatcher role;
            role.labels = labels;
            role.class_names = entry.class_names;
            role.rows = std::move(batcher);
            return role;
        });
}

}  // namespace cyxwiz
