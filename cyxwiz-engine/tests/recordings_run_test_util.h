#pragma once

// The batches of recordings with their texts as a run makes them
// (MakeRecordingsBatcher), for the tests that have no graph: the wired pins,
// the feature node's and Normalize's settings, the split and the Data Loader's.

#include "../src/core/audio_manifest.h"
#include "../src/core/data_types.h"
#include "../src/core/fitted_step.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/part_reader.h"
#include "../src/core/pitch_statistics.h"
#include "../src/core/recordings_batcher.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::test {

struct RecordingsRun {
    AudioPreprocessingConfig features;
    int batch_size = 4;
    SampleSplitSettings split;
    bool shuffle = true;
    uint32_t seed = 7;
    std::string normalize;  // Normalize's statistics; empty: no Normalize
    // The wired pins, of those the set has a column for.
    std::vector<std::string> wired = {kSpeechTextField, kSpeechSpeakerField, kSpeechAudioField, kSpeechDurationsField};
};

inline TrainingConfiguration RecordingsConfig(const DataRegistry::AudioDatasetEntry& entry, const RecordingsRun& run) {
    TrainingConfiguration config;
    config.audio_preprocessing = run.features;
    config.batch_size = run.batch_size;
    config.shuffle = run.shuffle;
    config.dataloader_seed = static_cast<int>(run.seed);
    config.preprocessing.has_normalization = !run.normalize.empty();
    if (!run.normalize.empty()) config.preprocessing.norm_statistics = run.normalize;
    config.loader_pins.recordings = true;
    config.loader_pins.pins = RecordingPins(entry.manifest->columns);
    const auto part = [&](const std::string& name, const std::string& type, bool wired) {
        CompiledFieldPin field;
        field.name = name;
        field.type = type;
        field.role = wired ? FieldRole::Input : FieldRole::Unwired;
        config.fields.push_back(field);
    };
    const bool aligned = entry.durations_mode != AudioDurationsMode::Column;
    for (const DataPin& pin : config.loader_pins.pins)
        part(pin.name, pin.type,
             !pin.columns.empty() && !(aligned && pin.type == kNumberListType) &&
                 std::find(run.wired.begin(), run.wired.end(), pin.name) != run.wired.end());
    if (run.features.pitch)
        for (const char* name : {kSpeechPitchField, kSpeechVoicedField}) part(name, {}, true);
    return config;
}

inline std::shared_ptr<RecordingsBatcher> RecordingsOf(const DataRegistry::AudioDatasetEntry& entry, const RecordingsRun& run) {
    return MakeRecordingsBatcher(entry, RecordingsConfig(entry, run), run.batch_size, run.split);
}

// What the fitted steps of such a run hold.
struct LearnedOfRecordings {
    std::optional<CharacterVocabulary> vocabulary;
    std::vector<std::string> speakers;
    std::optional<PitchStatistics> pitch;
    std::vector<std::string> scaled_speakers;  // the ones `pitch` has a part for
};
inline LearnedOfRecordings LearnedBy(const std::vector<FittedStep>& steps) {
    LearnedOfRecordings learned;
    if (const FittedStep* step = FindFittedStep(steps, kTextCharacters)) learned.vocabulary = CharacterVocabularyOf(*step);
    if (const FittedStep* step = FindFittedStep(steps, kCategoryValues, kSpeechSpeakerField)) learned.speakers = step->text.at("values");
    if (const FittedStep* step = FindFittedStep(steps, kAudioPitchStatistics)) learned.pitch = PitchStatisticsOf(*step);
    if (const FittedStep* step = FindFittedStep(steps, kCategoryValues, kSpeechPitchField)) learned.scaled_speakers = step->text.at("values");
    return learned;
}

}  // namespace cyxwiz::test
