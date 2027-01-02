#include "sound_recipe_preview.h"

#include "audio_augmentation.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "prepared_audio_reader.h"
#include "sound_feature_stats.h"
#include "sound_presentation.h"

#include "algorithms/arrayfire_host_materialization.h"

#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kName = "Recipe";

// The recordings a pin of the Audio Augmentation reads, as a run reads them.
std::shared_ptr<AudioAugmentationSource> PinRecordings(const std::string& dataset, int sample_rate, const char* what) {
    const auto entry = DataRegistry::Instance().CopyAudioDatasetEntry(dataset);
    if (!entry || !entry->manifest) throw std::runtime_error("'" + dataset + "' is not loaded: select Apply on its Data Input");
    auto recordings = std::make_shared<AugmentationRecordings>(*entry, sample_rate, what, kName);
    recordings->PrepareData();
    return recordings;
}

clip::Sound SoundOf(const af::array& wave, int sample_rate) {
    std::vector<float> samples(static_cast<size_t>(wave.elements()));
    MaterializeArrayFireToHost(af::flat(wave).as(f32), samples.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "Recipe preview", "arrayfire_sound_preview");
    clip::Sound sound;
    sound.sample_rate = sample_rate;
    sound.peaks = PeaksOf(samples);
    sound.level = LevelText(LevelOf(samples));
    sound.length = SoundLengthText(static_cast<double>(samples.size()) / sample_rate);
    sound.samples = std::make_shared<const std::vector<float>>(std::move(samples));
    return sound;
}

// Masked where the Audio Augmentation masks: at each band's mean over the
// recording, which is what a Normalize per bin makes 0.
af::array Masked(const af::array& values, size_t row, uint64_t round, const AudioPreprocessingConfig& config) {
    const auto frames = static_cast<int32_t>(values.dims(1));
    const af::array mean = af::tile(af::mean(values, 1), 1, static_cast<unsigned>(frames));
    return MaskAudioFeatures(values - mean, {frames}, {static_cast<int64_t>(row)}, round, config.augmentation,
                             AudioFeatureBlocks(config), config.options.frame_values.Count(), kName) +
           mean;
}

void AddDraws(const SoundRecipeRequest& request, SoundRecipePreview& preview) {
    const AudioPreprocessingConfig& config = request.config;
    const AudioAugmentationSpec& spec = config.augmentation;
    if (!config.has_augmentation || !preview.heard.sound.error.empty()) return;
    const int rate = preview.heard.sound.sample_rate;
    const std::vector<float>& samples = *preview.heard.sound.samples;
    const auto own = static_cast<int32_t>(samples.size());
    try {
        AudioAugmentationRecordings recordings;
        if (spec.RecordedNoise()) recordings.noise = PinRecordings(spec.noise_dataset, rate, "noise");
        if (spec.Room() && spec.rooms == AudioRooms::Recorded) recordings.rooms = PinRecordings(spec.rooms_dataset, rate, "room");
        const af::array wave(static_cast<dim_t>(samples.size()), samples.data());
        for (int draw = 0; draw < kShownSoundDraws; ++draw) {
            // An epoch's round with seed 0: the first three.
            const auto round = static_cast<uint64_t>(draw);
            af::array changed = wave;
            if (spec.OnWaveforms())
                changed = AugmentAudioWaveforms(wave, {own}, {static_cast<int64_t>(request.row)}, round, spec, rate, recordings, kName);
            SoundRecipePreview::Draw shown;
            shown.sound = SoundOf(changed, rate);
            if (config.has_feature_node) {
                af::array features = clip::FeaturesOf(*shown.sound.samples, rate, config);
                if (spec.OnFeatures()) features = Masked(features, request.row, round, config);
                shown.features = clip::FeaturePictureOf(features);
            }
            preview.draws.push_back(std::move(shown));
        }
    } catch (const std::exception& e) {
        preview.draws.clear();
        preview.draws_error = std::string("The changed recordings cannot be shown: ") + e.what();
    }
}

}  // namespace

size_t SoundRecipePreview::Bytes() const {
    size_t values = features.values.size();
    const auto add = [&values](const clip::Sound& sound) {
        if (sound.samples) values += sound.samples->size();
        values += sound.peaks.low.size() * 2;
    };
    add(original.sound);
    add(heard.sound);
    for (const HeardClip& step : after) add(step.sound);
    for (const Draw& draw : draws) {
        add(draw.sound);
        values += draw.features.values.size();
    }
    return values * sizeof(float);
}

std::string SoundRecipeKey(const SoundRecipeRequest& request) {
    // The key of the prepared set of these features says all but the draws.
    AudioPreprocessingConfig config = request.config;
    config.has_augmentation = config.reads_waves = false;
    std::string key = std::to_string(request.row) + "\n" + PreparedAudioKeyInUse(request.entry, std::move(config));
    for (const AudioPreprocessingConfig& step : request.through) key += "\n" + HeardClipKey(step);
    const AudioAugmentationSpec& spec = request.config.augmentation;
    if (request.config.has_augmentation)
        key += "\n" + AudioAugmentationSummary(spec) + "\n" + spec.noise_dataset + "\n" + spec.rooms_dataset;
    return key;
}

SoundRecipePreview PreviewSoundRecipe(const SoundRecipeRequest& request) {
    SoundRecipePreview preview;
    DataRegistry::AudioDatasetEntry whole = request.entry;
    whole.clip_mode = AudioClipMode::Whole;
    AudioPreprocessingConfig none = request.config;
    none.voice_activity.reset();
    none.level.reset();
    preview.original = HearClip(whole, none, request.row);
    preview.after.reserve(request.through.size());
    for (const AudioPreprocessingConfig& step : request.through) preview.after.push_back(HearClip(whole, step, request.row));
    // The last step's sound is what a whole clip's features are made from.
    preview.heard = request.entry.clip_mode != AudioClipMode::Whole ? HearClip(request.entry, request.config, request.row)
                    : preview.after.empty()                         ? preview.original
                                                                    : preview.after.back();
    if (request.config.has_feature_node && preview.original.sound.error.empty() && preview.heard.sound.error.empty()) {
        try {
            const int rate = preview.heard.sound.sample_rate;
            const af::array before = clip::FeaturesOf(*preview.original.sound.samples, rate, request.config),
                            made = clip::FeaturesOf(*preview.heard.sound.samples, rate, request.config);
            preview.features = clip::FeaturePictureOf(af::join(1, before, made));
            preview.original_share = static_cast<float>(before.dims(1)) / static_cast<float>(before.dims(1) + made.dims(1));
        } catch (const std::exception& e) {
            preview.features_error = std::string("The features cannot be shown: ") + e.what();
        }
    }
    AddDraws(request, preview);
    return preview;
}

}  // namespace cyxwiz
