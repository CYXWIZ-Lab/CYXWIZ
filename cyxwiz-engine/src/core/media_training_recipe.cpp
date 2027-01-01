#include "media_training_recipe.h"
#include "media_replay_identity.h"

#include "audio_clip_policy.h"
#include "audio_dataset_batcher.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "audio_shortest_clip.h"
#include "image_batchers.h"
#include "image_dataset_batcher.h"
#include "path_text.h"
#include "prepared_image_set.h"
#include "speech_batcher.h"
#include "sample_trace_partition.h"
#include <type_traits>
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <set>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

// Run once when recording history. Read the actual, unshuffled parts after
// filtering. Never decode media, change a phase or reconstruct a random split.
template<class Reader>
auto MediaAudit(std::shared_ptr<Reader> source, SampleSplitSettings split,
                std::shared_ptr<const AudioManifest> manifest = {}) {
    return [source, split, manifest](sample_trace::Facts& f) {
        const bool grouped = manifest && !manifest->group_column.empty();
        sample_trace::GroupCounter groups;
        const size_t n = source->SourceSampleCount();
        if (!n || n > 4000000) return;
        std::vector<int8_t> parts(n, -1);
        std::vector<int64_t> counts;
        std::vector<std::vector<int64_t>> classes;
        if constexpr (!std::is_same_v<Reader, SpeechBatcher>) {
            const size_t width = source->ClassNames().size();
            if (width && width <= 128 && n <= 250000)
                classes.assign(3, std::vector<int64_t>(width));
        }
        for (auto phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
            const auto& rows = source->Part(phase);
            const size_t role = counts.size();
            counts.push_back(static_cast<int64_t>(rows.size()));
            for (size_t row : rows) {
                if (row >= n || parts[row] != -1) return;
                parts[row] = static_cast<int8_t>(role);
                if (grouped && !split.whole_classes && manifest->rows.size() == n) {
                    const int id = manifest->rows[row].group;
                    if (id >= 0 && static_cast<size_t>(id) < manifest->group_names.size())
                        groups.Add(id, static_cast<int>(role));
                }
            }
            if constexpr (!std::is_same_v<Reader, SpeechBatcher>) {
                if (classes.empty() && !(split.whole_classes && n <= 250000)) continue;
                const auto labels = source->ClassesOf(phase);
                if (labels.size() != rows.size()) { classes.clear(); continue; }
                for (int c : labels) {
                    if (split.whole_classes) groups.Add(c, static_cast<int>(role));
                    if (classes.empty()) continue;
                    if (c < 0 || static_cast<size_t>(c) >= classes[role].size()) { classes.clear(); continue; }
                    ++classes[role][c];
                }
            }
        }
        if constexpr (std::is_same_v<Reader, ImageDatasetBatcher>) {
            for (size_t row : source->DecodeFailures()) {
                if (row >= n || parts[row] != -1) return;
                parts[row] = -2;
            }
        }
        f.indexed = static_cast<int64_t>(n);
        f.before_split = f.after_split = 0;
        for (size_t row = 0; row < n; ++row) {
            if (parts[row] >= 0) continue;
            const bool before = parts[row] == -1;
            ++(before ? f.before_split : f.after_split);
            auto& ids = before ? f.excluded_before : f.excluded_after;
            if (ids.size() < 64) ids.push_back(static_cast<int64_t>(row));
        }
        f.policy = split.whole_classes ? "Whole classes" : grouped ? "Grouped" : split.stratified ? "By class"
                                                                 : split.shuffle ? "Shuffled" : "Ordered";
        if (grouped || split.whole_classes) {
            const auto ratios = split_partition_detail::Normalize(split.train, split.val, split.test);
            f.groups = groups.Finish(split.whole_classes ? "Whole classes" : "Manifest groups",
                                     counts[0] + counts[1] + counts[2], {ratios.train, ratios.val, ratios.test});
        }
        f.seed = static_cast<int>(split.seed);
        f.assigned = std::move(counts);
        f.classes = std::move(classes);
        sample_trace::RecordPartition(f, parts.data(), parts.size());
    };
}

// The audio dataset wired to the Data Split as `part` (validation / test), as
// training and Run Test read it: a loaded audio dataset whose classes are the
// training dataset's, in the same order, or the model's outputs would not
// line up, and whose clips have its sample rate and length, or the same
// feature node would make other features of them; with Whole clip, whose
// shortest recording keeps a step through the run's Conv1D section (Compile
// checks it too; the set may be loaded or replaced after the compile). Empty
// with the reason in `error` otherwise.
std::optional<DataRegistry::AudioDatasetEntry> WiredAudioEntry(const DatasetSourceRef& role, const std::string& part,
                                                               const DataRegistry::AudioDatasetEntry& training,
                                                               const TrainingConfiguration& config,
                                                               std::string& error,
                                                               const media_replay::Roles<media_replay::Audio>* held = nullptr) {
    const auto entry = held ? held->Get(role.dataset_name) : DataRegistry::Instance().CopyAudioDatasetEntry(role.dataset_name);
    if (!entry) {
        error = "'" + role.dataset_name + "' is wired as " + part + " but is not a loaded audio dataset";
        return std::nullopt;
    }
    if (const std::string refusal = AudioPairedSpeechRefusal(role.dataset_name, *entry); !refusal.empty()) {
        error = refusal + " (wired as " + part + ")";
        return std::nullopt;
    }
    if (!entry->class_names.empty() && !training.class_names.empty() && entry->class_names != training.class_names) {
        error = "'" + role.dataset_name + "' (wired as " + part +
                ") has other classes than the training dataset; they must be the same, in the same order";
        return std::nullopt;
    }
    const int64_t samples = AudioClipSamples(entry->target_sr, entry->max_duration),
                  training_samples = AudioClipSamples(training.target_sr, training.max_duration);
    if (entry->clip_mode != training.clip_mode) {
        error = "'" + role.dataset_name + "' (wired as " + part + ") cuts its clips by '" + AudioClipModeWord(entry->clip_mode) +
                "', the training dataset by '" + AudioClipModeWord(training.clip_mode) +
                "'; load it with the same clip length choice";
        return std::nullopt;
    }
    const bool whole = training.clip_mode == AudioClipMode::Whole;
    if (entry->target_sr != training.target_sr || (!whole && samples != training_samples)) {
        error = "'" + role.dataset_name + "' (wired as " + part + ") gives clips of " + std::to_string(samples) +
                " samples at " + std::to_string(entry->target_sr) + " Hz, the training dataset " +
                std::to_string(training_samples) + " samples at " + std::to_string(training.target_sr) +
                " Hz; load it with the same sample rate and length";
        return std::nullopt;
    }
    if (whole) {
        const auto bounds = AudioSetClipBounds(*entry);
        if (const auto refusal = RefuseShortestClip(
                config, {entry->target_sr, bounds.shortest, bounds.samples},
                "'" + role.dataset_name + "' (wired as " + part + ")")) {
            error = refusal->message;
            return std::nullopt;
        }
    }
    return entry;
}

// The run's split names the entry's group column (its manifest's), which
// its batcher keeps whole: the run's split and its record say the same.
void RecordEntryGroups(TrainingConfiguration& config, const DataRegistry::AudioDatasetEntry& entry) {
    config.dataset_roles.policy.group_column.clear();
    config.dataset_roles.manifest.group_column.clear();
    SetSplitGroupColumn(config.dataset_roles, AudioGroupColumn(entry));
}

// Run Test on the Data Split's test part: it is the trained split's only
// with the same groups (a split without a test part says so where the test
// role is built).
void CheckTestGroups(const TrainingConfiguration& config, const TrainedRun* trained,
                     const DataRegistry::AudioDatasetEntry& entry) {
    if (config.test_ratio <= 0.0f) return;
    const std::string kept = (trained ? trained->config : config).dataset_roles.policy.group_column;
    if (std::string change = AudioSplitGroupChange(kept, AudioGroupColumn(entry)); !change.empty())
        throw std::runtime_error(change);
}

// The recordings as they are loaded now, against the trained run's: the
// graph's own settings were compared before (TrainedGraphChange).
void CheckTrainedRecordings(const TrainedRun* trained, const TrainingConfiguration& config) {
    if (!trained) return;
    const std::string changed = TrainedGraphChange(trained->config, config);
    if (!changed.empty())
        throw std::runtime_error("the recordings are not read as the model's were (" + changed +
                                 "); load them as they were, or train again");
}

// A paired speech set (TOFIX251 251.13): a graph on its Data Input's named
// pins reads the speech batcher's parts, Train, Validation and Test from the
// Data Split's ratios (a wired Validation or Test set is refused at Compile).
// The character vocabulary and the speaker map are fitted on the Train rows
// when training starts and kept with the model, as Normalize's statistics are
// (the executor's PrepareFittedSteps, TrainingConfiguration::fitted_steps and
// every checkpoint's preparation); Run Test and a resume read the model's.
TrainingRecipe SpeechTrainingRecipe(DataRegistry::AudioDatasetEntry speech_entry) {
    // A graph that reads the set as labelled clips (no named pins): refused by name.
    const auto clips_refusal = [speech_entry](const TrainingConfiguration& config) {
        return config.HasFields() ? std::string()
                                  : AudioPairedSpeechRefusal(PathText(speech_entry.csv_path.filename()), speech_entry);
    };
    return MakeTrainingRecipe(
        "Training Model (Paired speech)", "Training from Paired Speech",
        [speech_entry, clips_refusal](TrainingConfiguration config, int batch_size,
                                      std::string& error) -> std::unique_ptr<TrainingExecutor> {
            error = clips_refusal(config);
            if (!error.empty()) return nullptr;
            RecordEntryGroups(config, speech_entry);
            std::shared_ptr<SpeechBatcher> batcher;
            try {
                batcher = MakeSpeechTrainingBatcher(speech_entry, config, batch_size, AudioTrainingSplit(config));
            } catch (const std::exception& e) {
                error = e.what();
                return nullptr;
            }
            if (batcher->GetNumSamples() == 0) {
                error = "the Data Split leaves no recordings to train on";
                return nullptr;
            }
            ApplyAudioInputShape(batcher->FeatureShape(), config);
            spdlog::info("TrainingManager: paired speech {} train / {} validation / {} test recordings, features [up to "
                         "{} frames x {} bins], split seed={}",
                         batcher->SamplesIn(BatcherPhase::Train), batcher->SamplesIn(BatcherPhase::Val),
                         batcher->SamplesIn(BatcherPhase::Test), batcher->FeatureShape().frames,
                         batcher->FeatureShape().bins, config.split_seed);

            // One batcher, three parts by phase.
            RoleBatchers batchers;
            batchers.folder_fingerprints = [name = config.dataset_name, manifest = speech_entry.manifest] {
                return std::map<std::string, std::string>{{name, manifest->fingerprint}};
            };
            batchers.train = batcher;
            batchers.describe_split = MediaAudit(batcher, AudioTrainingSplit(config), speech_entry.manifest);
            if (batcher->SamplesIn(BatcherPhase::Val) > 0) batchers.dev = batcher;
            if (batcher->SamplesIn(BatcherPhase::Test) > 0) batchers.test = batcher;
            return std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::Roles(std::move(batchers)));
        },
        // Run Test: the split's test recordings, read with the trained steps
        // (ruling Q6: the loss and accuracy, no per-row results).
        [speech_entry, clips_refusal](TrainingConfiguration& config, int batch_size, const TrainedRun* trained,
                                      const std::function<bool()>& stopped) {
            if (std::string refusal = clips_refusal(config); !refusal.empty()) throw std::runtime_error(refusal);
            CheckTestGroups(config, trained, speech_entry);
            auto batcher = MakeSpeechTrainingBatcher(speech_entry, config, batch_size, AudioTrainingSplit(config));
            if (batcher->SamplesIn(BatcherPhase::Test) == 0)
                throw std::runtime_error("no test recordings: the Data Split's Test ratio is 0");
            ApplyAudioInputShape(batcher->FeatureShape(), config);
            batcher->PrepareData(stopped);
            // The vocabulary, the speaker map and the statistics the model
            // trained with (its run's, or its checkpoint's), never fitted on
            // the recordings tested.
            batcher->PrepareFittedSteps(trained ? trained->config.fitted_steps : config.fitted_steps, false);
            CheckTrainedRecordings(trained, config);
            batcher->SetPhase(BatcherPhase::Test);
            batcher->Reset();
            TestRoleBatcher role;
            role.rows = std::move(batcher);
            return role;
        });
}

}  // namespace

// The original image-v1 proof included Windows separator spelling, even in
// the prepared header. Recover it only from the current project's own cache.
// Neither a recorded path nor a header's cache key determines what we open.
static ImageSetSource ReplayImageSource(const DataRegistry::ImageDatasetEntry& entry, const std::string& name,
                                        const TrainingConfiguration* config, const std::string& manifest) {
    ImageSetSource local(entry);
#ifdef _WIN32
    if (!config || manifest.empty()) return local;
    const auto files = nlohmann::json::parse(manifest, nullptr, false);
    if (!files.contains(name)) return local;
    const auto& saved = files.at(name);
    if (!saved.is_object() || saved.value("replay_reader", "") != "image-v1") return local;
    const auto expected = saved.value("folder_fingerprint", "");
    if (expected.empty()) return local;
    if (local.labels_csv.empty() && ImageSetFingerprint(local) == expected) return local;
    std::set<std::pair<std::string, std::string>> seen;
    std::vector<std::pair<ImageSetSource, std::filesystem::path>> candidates;
    for (const auto& set : ListPreparedImageSets(local)) {
        if (ImagePathIdentity(set.folder) != local.folder_path || ImagePathIdentity(set.labels_csv) != local.labels_csv ||
            !seen.emplace(set.folder, set.labels_csv).second) continue;
        auto source = local;
        source.folder_path = set.folder;
        source.labels_csv = set.labels_csv;
        if (ImageSetFingerprint(source) != expected) continue;
        const auto path = media_replay::PreparedPath(source, *config)();
        if (!std::filesystem::is_regular_file(path)) continue;
        if (local.labels_csv.empty()) return source;
        candidates.emplace_back(std::move(source), path);
    }
    // Normally there is one spelling. Avoid a second read of all image bytes
    // unless multiple CSV spellings have the same folder fingerprint.
    if (candidates.size() == 1) return candidates.front().first;
    for (const auto& [source, path] : candidates) {
        ReplayDigest hash({});
        std::string folder;
        if (!media_replay::Describe(source, hash, folder).empty()) continue;
        hash.Add(hash.File(path));
        if (hash.Finish() == saved.value("replay_sha256", "")) return source;
    }
#else
    (void)name;
    (void)config;
    (void)manifest;
#endif
    return local;
}

TrainingRecipe ImageTrainingRecipe(DataRegistry::ImageDatasetEntry original, const TrainingConfiguration* run_config,
                                   const std::string& image_manifest) {
    const auto image_entry = ReplayImageSource(original, run_config ? run_config->dataset_name : "", run_config, image_manifest);
    const auto resolve = [run_config, image_manifest](const DataRegistry& registry, const std::string& name)
        -> std::optional<ImageSetSource> {
        const auto entry = registry.CopyImageDatasetEntry(name);
        if (!entry) return std::nullopt;
        return ReplayImageSource(*entry, name, run_config, image_manifest);
    };
    media_replay::Roles<media_replay::Images> held(run_config, image_entry, "image", resolve);
    auto inputs = std::move(held.inputs);
    auto recipe = MakeTrainingRecipe(
        "Training Model (Image)", "Training from Image Dataset",
        [image_entry, held](TrainingConfiguration config, int, std::string& error) -> std::unique_ptr<TrainingExecutor> {
            // A Validation or Test image dataset wired to the Data Split (TOFIX178
            // 1.5): read in full as that part, through the same image steps.
            std::optional<ImageSetSource> dev_entry, test_entry;
            for (auto [role, entry] : {std::pair{&config.dataset_roles.dev, &dev_entry},
                                       std::pair{&config.dataset_roles.test, &test_entry}}) {
                if (!role->IsSupplied() || role->joined_to_training) continue;
                *entry = held.Get(role->dataset_name);
                if (!*entry) {
                    error = "'" + role->dataset_name + "' is wired as " +
                            (role == &config.dataset_roles.dev ? "validation" : "test") +
                            " but is not a loaded image dataset";
                    return nullptr;
                }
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
                const auto make_batcher = [&](const ImageSetSource& entry,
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
                batchers.folder_fingerprints = [names = run.dataset_roles, train_name = run.dataset_name, image_entry,
                                                dev_entry, test_entry] {
                    std::map<std::string, std::string> files{{train_name, ImageSetFingerprint(image_entry)}};
                    if (dev_entry) files[names.dev.dataset_name] = ImageSetFingerprint(*dev_entry);
                    if (test_entry) files[names.test.dataset_name] = ImageSetFingerprint(*test_entry);
                    return files;
                };
                batchers.train = batcher;
                batchers.describe_split = MediaAudit(batcher, split);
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
        ImageTestRole(std::move(original)));
    recipe.replay_inputs = std::move(inputs);
    return recipe;
}

TrainingRecipe AudioTrainingRecipe(DataRegistry::AudioDatasetEntry audio_entry, const TrainingConfiguration* run_config) {
    // Recordings with their text train through the Data Loader's named pins.
    if (audio_entry.paired) return SpeechTrainingRecipe(std::move(audio_entry));
    media_replay::Roles<media_replay::Audio> held(run_config, audio_entry, "audio", &DataRegistry::CopyAudioDatasetEntry);
    auto inputs = std::move(held.inputs);
    if (run_config && run_config->audio_preprocessing.has_augmentation) {
        const auto& spec = run_config->audio_preprocessing.augmentation;
        if (spec.RecordedNoise() || (spec.Room() && spec.rooms == AudioRooms::Recorded)) inputs.clear();
    }
    auto recipe = MakeTrainingRecipe(
        "Training Model (Audio)", "Training from Audio Dataset",
        [audio_entry, held](TrainingConfiguration config, int batch_size,
                      std::string& error) -> std::unique_ptr<TrainingExecutor> {
            // AudioDatasetBatcher loads with the entry's settings and computes
            // the features config.audio_preprocessing describes (Spectrogram /
            // MelSpectrogram / MFCC / AudioAugmentation nodes), or gives the
            // raw waveform when the graph has no feature node.
            // The run's label policy, made from the clips' Train part (the
            // loss's balanced class weights, the class names) and read by a
            // wired Validation / Test set; the role transform refuses a loss
            // that cannot read the clips' labels.
            std::shared_ptr<const LabelPolicy> labels;
            std::shared_ptr<AudioDatasetBatcher> batcher;
            std::map<std::string, std::string> recordings;  // the Audio Augmentation's own, by dataset
            RecordEntryGroups(config, audio_entry);
            try {
                batcher = MakeAudioTrainingBatcher(audio_entry, config, batch_size, AudioTrainingSplit(config), &labels);
                recordings = ReadAugmentationRecordings(*batcher, config);
            } catch (const std::exception& e) {
                error = e.what();
                return nullptr;
            }
            if (batcher->GetNumSamples() == 0) {
                error = "the Data Split leaves no recordings to train on";
                return nullptr;
            }

            ApplyAudioInputShape(batcher->FeatureShape(), config);

            // No worker count: the prepared set decodes on every core and no
            // batch decodes (prepared_audio_set.h).
            spdlog::info("TrainingManager: Audio dataset {} train / {} validation / {} test clips, input_size={} "
                         "({} frames x {} bins), split seed={}", batcher->SamplesIn(BatcherPhase::Train),
                         batcher->SamplesIn(BatcherPhase::Val), batcher->SamplesIn(BatcherPhase::Test),
                         config.input_size, batcher->FeatureShape().frames, batcher->FeatureShape().bins,
                         config.split_seed);

            // A Validation or Test audio dataset wired to the Data Split (the
            // compiler gave its share to train): read whole as that part, with
            // the same features. Its classes and its clips' rate and length must
            // be the training set's (WiredAudioEntry).
            std::shared_ptr<AudioDatasetBatcher> wired_dev, wired_test;
            for (auto [role, wired] : {std::pair{&config.dataset_roles.dev, &wired_dev},
                                       std::pair{&config.dataset_roles.test, &wired_test}}) {
                if (!role->IsSupplied() || role->joined_to_training) continue;
                const bool dev = role == &config.dataset_roles.dev;
                const std::string part = dev ? "validation" : "test";
                const auto entry = WiredAudioEntry(*role, part, audio_entry, config, error, &held);
                if (!entry) return nullptr;
                std::shared_ptr<AudioDatasetBatcher> set;
                try {
                    set = MakeAudioTrainingBatcher(*entry, config, batch_size,
                                                   SampleSplitSettings{0.0f, dev ? 1.0f : 0.0f, dev ? 0.0f : 1.0f, false,
                                                                       static_cast<uint32_t>(config.split_seed)},
                                                   labels ? &labels : nullptr);
                    if (config.audio_preprocessing.AugmentsHeldOut()) set->ShareAugmentationRecordings(*batcher);
                } catch (const std::exception& e) {
                    error = "'" + role->dataset_name + "' (wired as " + part + "): " + e.what();
                    return nullptr;
                }
                if (set->SamplesIn(dev ? BatcherPhase::Val : BatcherPhase::Test) == 0) {
                    error = "'" + role->dataset_name + "' (wired as " + part + ") has no clips";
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
            batchers.folder_fingerprints = [names = config.dataset_roles, train_name = config.dataset_name, batcher,
                                            wired_dev, wired_test, recordings] {
                std::map<std::string, std::string> files = recordings;
                files[train_name] = batcher->FilesFingerprint();
                if (wired_dev) files[names.dev.dataset_name] = wired_dev->FilesFingerprint();
                if (wired_test) files[names.test.dataset_name] = wired_test->FilesFingerprint();
                return files;
            };
            batchers.train = batcher;
            batchers.describe_split = MediaAudit(batcher, AudioTrainingSplit(config), audio_entry.manifest);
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
        [audio_entry](TrainingConfiguration& config, int batch_size, const TrainedRun* trained,
                      const std::function<bool()>& stopped) {
            const DatasetSourceRef& wired = config.dataset_roles.test;
            const bool whole = wired.IsSupplied() && !wired.joined_to_training;
            DataRegistry::AudioDatasetEntry entry = audio_entry;
            if (whole) {
                // Checked as training checks it: other classes or clips are refused.
                std::string error;
                const auto found = WiredAudioEntry(wired, "test", audio_entry, config, error);
                if (!found) throw std::runtime_error(error);
                entry = *found;
            }
            if (!whole) CheckTestGroups(config, trained, entry);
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
            // The noises and rooms the test clips get, when they get any.
            if (config.audio_preprocessing.AugmentsHeldOut()) (void)ReadAugmentationRecordings(*batcher, config);
            // The test part's clips (GetNumSamples counts the current phase's,
            // Train's until SetPhase below): a wired set holds them all.
            if (batcher->SamplesIn(BatcherPhase::Test) == 0) {
                std::string error = whole ? "'" + wired.dataset_name + "' (wired as test) has no clips"
                                          : "no test clips: the Data Split's Test ratio is 0 and no Test Dataset is wired";
                throw std::runtime_error(error);
            }
            ApplyAudioInputShape(batcher->FeatureShape(), config);
            // The prepared audio set, made or opened here on the testing
            // thread's device: the one the training run read when it ran on
            // this device with these settings. The test's Stop ends a first
            // preparation (no file is left).
            batcher->PrepareData(stopped);
            // The statistics the model trained with (its run's, or its
            // checkpoint's), never fitted on the clips tested.
            batcher->PrepareFittedSteps(trained ? trained->config.fitted_steps : config.fitted_steps, false);
            CheckTrainedRecordings(trained, config);
            batcher->SetPhase(BatcherPhase::Test);
            batcher->Reset();
            TestRoleBatcher role;
            role.labels = labels;
            role.class_names = RunClassNames(labels.get(), entry.class_names);
            role.rows = std::move(batcher);
            return role;
        });
    recipe.replay_inputs = std::move(inputs);
    return recipe;
}

}  // namespace cyxwiz
