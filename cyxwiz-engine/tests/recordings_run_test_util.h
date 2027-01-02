#pragma once

// A made-up table of recordings and what is said in them, and its batches as a
// run makes them (MakePinsBatcher), for the tests that have no graph: the wired
// pins, the feature node's and Normalize's settings, the split and the Data
// Loader's.

#include "audio_file_test_util.h"
#include "data_column_test_util.h"

#include "../src/core/data_types.h"
#include "../src/core/fitted_step.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/part_reader.h"
#include "../src/core/path_text.h"
#include "../src/core/pins_batcher.h"
#include "../src/core/pitch_statistics.h"
#include "../src/core/run_pins.h"
#include "../src/core/sample_split.h"
#include "../src/core/sound_reader.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyxwiz::test {

// Its columns are file, text, speaker and durations; one without cells is not there.
struct Recordings {
    std::filesystem::path folder;  // the files lie in it
    int rate = 0;                  // the sounds are read at; 0: the rate most of them have
    std::vector<std::string> files, texts, speakers, durations;  // by row
    std::map<std::string, std::string> counted = {{"counted_in", "mel_frames"}};  // how the durations are read
    bool lowercase = true;
    std::string group;  // the column whose rows stay in one part of the split; empty: none
    std::shared_ptr<arrow::Table> table{};  // of these cells (Filled)

    bool Has(const std::string& column) const { return table->schema()->GetFieldIndex(column) >= 0; }
    std::shared_ptr<const ColumnSounds> Sounds() const { return SoundsOfColumn(table->GetColumnByName("file"), PathText(folder), rate); }
    std::vector<std::string> TextsOf(const std::vector<size_t>& rows) const {
        std::vector<std::string> of;
        for (const size_t row : rows) of.push_back(texts.at(row));
        return of;
    }
};

inline Recordings Filled(Recordings set) {
    std::vector<std::pair<std::string, data_columns_test::Column>> columns;
    for (const auto& [name, cells] : {std::pair{"file", &set.files}, std::pair{"text", &set.texts}, std::pair{"speaker", &set.speakers},
                                      std::pair{"durations", &set.durations}})
        if (!cells->empty()) columns.push_back({name, data_columns_test::Texts({cells->begin(), cells->end()})});
    set.table = data_columns_test::TableOf(columns);
    return set;
}

struct RecordingsRun {
    AudioPreprocessingConfig features;
    int batch_size = 4;
    SampleSplitSettings split;
    bool shuffle = true;
    uint32_t seed = 7;
    std::string normalize{};  // Normalize's statistics; empty: no Normalize
    // The wired pins, of those the table has a column for.
    std::vector<std::string> wired = {kSpeechTextField, kSpeechSpeakerField, kSpeechAudioField, kSpeechDurationsField};
};

inline TrainingConfiguration RecordingsConfig(const Recordings& set, const RecordingsRun& run) {
    TrainingConfiguration config;
    config.audio_preprocessing = run.features;
    config.batch_size = run.batch_size;
    config.shuffle = run.shuffle;
    config.dataloader_seed = static_cast<int>(run.seed);
    config.train_ratio = run.split.train, config.val_ratio = run.split.val, config.test_ratio = run.split.test;
    config.stratified = false;
    config.split_seed = static_cast<int>(run.split.seed);
    config.dataset_roles.policy.shuffle = run.split.shuffle;
    config.dataset_roles.policy.group_column = set.group;
    config.preprocessing.has_normalization = !run.normalize.empty();
    if (!run.normalize.empty()) config.preprocessing.norm_statistics = run.normalize, config.preprocessing.norm_part = kSpeechAudioField;
    LoaderPins& loader = config.loader_pins;
    loader.folder = PathText(set.folder);
    if (set.rate > 0) loader.readings["file"][kSampleRateReading] = std::to_string(set.rate);
    if (!set.lowercase) loader.readings["text"]["lower_case"] = "false";
    loader.readings["durations"] = set.counted;
    int id = 100;
    const auto part = [&](const std::string& name, const std::string& type, const std::string& made_of) {
        CompiledFieldPin field;
        field.name = name;
        field.type = type;
        field.pin_id = id++;
        field.role = FieldRole::Input;
        field.made_of = made_of;
        config.fields.push_back(field);
    };
    for (const auto& [name, type, column] : {std::tuple{kSpeechTextField, kTextType, "text"}, std::tuple{kSpeechSpeakerField, kCategoryType, "speaker"},
                                             std::tuple{kSpeechAudioField, kSoundType, "file"}, std::tuple{kSpeechDurationsField, kNumberListType, "durations"}}) {
        if (!set.Has(column)) continue;
        DataPin pin;
        pin.name = name;
        pin.type = type;
        pin.columns = {column};
        if (pin.type == kNumberListType) pin.stored_as = DataType::Int32;
        loader.column_types[column] = type;
        loader.pins.push_back(pin);
        if (pin.type == kSoundType) loader.sounds[name].features = run.features;
        part(name, type, {});
        if (std::find(run.wired.begin(), run.wired.end(), name) == run.wired.end()) config.fields.back().role = FieldRole::Unwired;
    }
    if (run.features.pitch)
        for (const char* name : {kSpeechPitchField, kSpeechVoicedField}) part(name, {}, kSpeechAudioField);
    return config;
}

inline std::shared_ptr<PinsBatcher> BatchesOf(const Recordings& set, const TrainingConfiguration& config) {
    std::shared_ptr<const LabelPolicy> labels;
    return MakePinsBatcher(config, set.table, "", config.batch_size, labels);
}
inline std::shared_ptr<PinsBatcher> RecordingsOf(const Recordings& set, const RecordingsRun& run) { return BatchesOf(set, RecordingsConfig(set, run)); }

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
