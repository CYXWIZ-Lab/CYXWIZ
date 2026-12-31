#pragma once

// Small sets of pictures, sounds and speech that say what was drawn for a row:
// a picture is dark on the left and light on the right, so a flip shows; a
// sound's sample t has the value t / 32768, so a window's first value is its
// place. `ReadPass` reads a batcher to the end and writes its rows as text
// ("3 1 4|0 2": two batches) with what the values say of each.

#include "audio_file_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/prepared_image_set.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::test {

constexpr int kMediaRate = 8000;

// 15 recordings: 8 of class a, 5 of b, 2 of c; recording i has 200 + 90 * (i * 7 % 15) samples.
inline size_t SoundSamples(size_t row) { return 200 + 90 * (row * 7 % 15); }

inline DataRegistry::AudioDatasetEntry WriteSoundSet(const std::filesystem::path& folder, AudioClipMode mode,
                                                     float seconds) {
    const std::vector<size_t> of_class = {8, 5, 2};
    size_t row = 0;
    for (size_t c = 0; c < of_class.size(); ++c)
        for (size_t i = 0; i < of_class[c]; ++i, ++row) {
            std::vector<float> ramp(SoundSamples(row));
            for (size_t t = 0; t < ramp.size(); ++t) ramp[t] = static_cast<float>(t) / 32768.0f;
            WriteAudio(folder / std::string(1, static_cast<char>('a' + c)) / ("r" + std::to_string(i) + ".wav"), kWav,
                       kMediaRate, ramp);
        }
    DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = true;
    entry.target_sr = kMediaRate;
    entry.max_duration = seconds;
    entry.clip_mode = mode;
    LoadAudioManifest(entry);
    return entry;
}

// 14 pictures of 4 x 4: 8 of class a, 4 of b, 2 of c.
inline std::shared_ptr<const PreparedImageSet> WritePictureSet(const std::filesystem::path& folder,
                                                               DataRegistry::ImageDatasetEntry* made = nullptr) {
    const std::vector<size_t> of_class = {8, 4, 2};
    size_t row = 0;
    for (size_t c = 0; c < of_class.size(); ++c)
        for (size_t i = 0; i < of_class[c]; ++i, ++row) {
            const auto path = folder / std::string(1, static_cast<char>('a' + c)) / ("p" + std::to_string(i) + ".ppm");
            std::filesystem::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            out << "P6\n4 4\n255\n";
            for (int p = 0; p < 16; ++p)
                for (int k = 0; k < 3; ++k) out.put(static_cast<char>(p % 4 < 2 ? 0 : 60 + 10 * row + k));
        }
    DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = folder.string();
    entry.layout = 0;
    entry.num_images = row;
    entry.num_classes = of_class.size();
    entry.class_names = {"a", "b", "c"};
    if (made) *made = entry;
    PreparedImageSpec spec;
    spec.width = spec.height = 4;
    return PrepareImageSet(entry, spec).set;
}

// 13 tones with texts of 2 to 14 characters and three speakers, 7 / 4 / 2 rows.
inline DataRegistry::AudioDatasetEntry WriteSpeechSet(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text|speaker\n";
    for (size_t row = 0; row < 13; ++row) {
        const std::string name = "r" + std::to_string(row) + ".wav";
        WriteAudio(folder / name, kWav, kMediaRate, Tone(1200 + 350 * (row * 5 % 13), 300.0 + 60.0 * static_cast<double>(row), kMediaRate));
        out << name << '|' << std::string("a bird in a tree").substr(0, 2 + row * 4 % 13) << "x|"
            << (row % 13 < 7 ? "ann" : row < 11 ? "bob" : "cid") << "\n";
    }
    out.close();
    DataRegistry::AudioDatasetEntry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kMediaRate;
    entry.clip_mode = AudioClipMode::Whole;
    LoadAudioManifest(entry);
    return entry;
}

inline AudioPreprocessingConfig SmallMel() {
    AudioPreprocessingConfig mel;
    mel.has_feature_node = true;
    mel.feature_type = AudioFeatureType::MelSpectrogram;
    mel.spec.sample_rate = kMediaRate;
    mel.spec.n_fft = 256;
    mel.spec.hop_length = 64;
    mel.spec.n_mels = 8;
    return mel;
}

// Every value of a batch, in one number (FNV-1a over the bytes).
inline uint64_t BatchHash(const Batch& batch, uint64_t hash = 1469598103934665603ull) {
    const auto add = [&hash](const void* data, size_t bytes) {
        const auto* at = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < bytes; ++i) hash = (hash ^ at[i]) * 1099511628211ull;
    };
    const auto tensor = [&](const Tensor& t) {
        if (!TensorHasValues(t)) return;
        for (const size_t d : t.Shape()) add(&d, sizeof d);
        switch (t.GetDataType()) {
            case DataType::Float32: add(t.ReadData<float>(), t.NumElements() * sizeof(float)); break;
            case DataType::Int32: add(t.ReadData<int32_t>(), t.NumElements() * sizeof(int32_t)); break;
            case DataType::Int64: add(t.ReadData<int64_t>(), t.NumElements() * sizeof(int64_t)); break;
            default: break;
        }
    };
    tensor(batch.data);
    tensor(batch.labels);
    tensor(batch.lengths);
    for (const auto& field : batch.fields) {
        tensor(field.values);
        tensor(field.lengths);
    }
    add(batch.row_ids.data(), batch.row_ids.size() * sizeof(int64_t));
    return hash;
}

struct PassText {
    std::string rows;   // "3 1 4|0 2"
    std::string drawn;  // what `say` answers for each row, in the same shape
    std::vector<uint64_t> hashes;
    size_t batches = 0;
    bool last_marked = true;  // `last` is set on the pass's final batch alone
    bool operator==(const PassText&) const = default;
};

// `say`: what row i of a batch shows ("1" flipped, a window's place); null: nothing.
inline PassText ReadPass(IBatcher& batcher, const std::function<std::string(const Batch&, size_t)>& say = {}) {
    PassText pass;
    while (!batcher.IsEpochComplete()) {
        const Batch batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        if (pass.batches) {
            pass.rows += '|';
            pass.drawn += '|';
        }
        for (size_t i = 0; i < batch.size; ++i) {
            pass.rows += (i ? " " : "") + std::to_string(batch.row_ids[i]);
            if (say) pass.drawn += (i ? " " : "") + say(batch, i);
        }
        pass.hashes.push_back(BatchHash(batch));
        ++pass.batches;
        pass.last_marked = pass.last_marked && batch.last == batcher.IsEpochComplete();
    }
    return pass;
}

// A picture's first pixel is light: it was flipped.
inline std::string Flipped(const Batch& batch, size_t i) {
    const float* values = batch.data.ReadData<float>();
    return values[i * (batch.data.NumElements() / batch.size)] > 0.1f ? "1" : "0";
}

// The place in the recording of a raw waveform's first sample.
inline std::string WindowStart(const Batch& batch, size_t i) {
    const float* values = batch.data.ReadData<float>();
    return std::to_string(std::lround(values[i * (batch.data.NumElements() / batch.size)] * 32768.0f));
}

}  // namespace cyxwiz::test
