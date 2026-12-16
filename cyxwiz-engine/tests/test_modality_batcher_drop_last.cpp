#include "oracle/oracle_test.h"
#include "role_transform_test_util.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/audio_augmentation.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/image_dataset_batcher.h"
#include "../src/core/image_utils.h"
#include "../src/core/model_input_normalization.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void WriteLe16(std::ofstream& out, uint16_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
}

void WriteLe32(std::ofstream& out, uint32_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
    out.put(static_cast<char>((value >> 16) & 0xff));
    out.put(static_cast<char>((value >> 24) & 0xff));
}

// two_tone: the second row is the inverse colour, so the image is not uniform.
void WriteBmp24(const fs::path& path, uint8_t red, uint8_t green, uint8_t blue,
                bool two_tone = false) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    Check(out.good(), "failed to create BMP fixture " + path.string());

    constexpr uint32_t width = 2;
    constexpr uint32_t height = 2;
    constexpr uint32_t row_bytes = 8;
    constexpr uint32_t pixel_bytes = row_bytes * height;
    constexpr uint32_t data_offset = 54;

    out.write("BM", 2);
    WriteLe32(out, data_offset + pixel_bytes);
    WriteLe16(out, 0);
    WriteLe16(out, 0);
    WriteLe32(out, data_offset);
    WriteLe32(out, 40);
    WriteLe32(out, width);
    WriteLe32(out, height);
    WriteLe16(out, 1);
    WriteLe16(out, 24);
    WriteLe32(out, 0);
    WriteLe32(out, pixel_bytes);
    WriteLe32(out, 2835);
    WriteLe32(out, 2835);
    WriteLe32(out, 0);
    WriteLe32(out, 0);

    for (uint32_t row = 0; row < height; ++row) {
        const bool inverse = two_tone && row == 1;
        for (uint32_t column = 0; column < width; ++column) {
            out.put(static_cast<char>(inverse ? 255 - blue : blue));
            out.put(static_cast<char>(inverse ? 255 - green : green));
            out.put(static_cast<char>(inverse ? 255 - red : red));
        }
        out.put(0);
        out.put(0);
    }
}

void WriteMonoWav16(const fs::path& path,
                    const std::vector<int16_t>& samples,
                    uint32_t sample_rate) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    Check(out.good(), "failed to create WAV fixture " + path.string());

    constexpr uint16_t channels = 1;
    constexpr uint16_t bits_per_sample = 16;
    constexpr uint16_t block_align = channels * bits_per_sample / 8;
    const uint32_t byte_rate = sample_rate * block_align;
    const uint32_t data_bytes =
        static_cast<uint32_t>(samples.size() * sizeof(int16_t));

    out.write("RIFF", 4);
    WriteLe32(out, 36 + data_bytes);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    WriteLe32(out, 16);
    WriteLe16(out, 1);
    WriteLe16(out, channels);
    WriteLe32(out, sample_rate);
    WriteLe32(out, byte_rate);
    WriteLe16(out, block_align);
    WriteLe16(out, bits_per_sample);
    out.write("data", 4);
    WriteLe32(out, data_bytes);
    for (int16_t sample : samples) {
        WriteLe16(out, static_cast<uint16_t>(sample));
    }
}

std::vector<int16_t> MakeWave(int offset) {
    std::vector<int16_t> samples(128);
    for (size_t i = 0; i < samples.size(); ++i) {
        const int phase = static_cast<int>((i + offset) % 8);
        samples[i] = static_cast<int16_t>((phase - 4) * 2500);
    }
    return samples;
}

std::vector<size_t> CollectBatchSizes(cyxwiz::IBatcher& batcher) {
    std::vector<size_t> sizes;
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid(), "incomplete modality batch should be valid");
        // The pass's final batch, and only it, says so (TOFIX242 2.1c)
        Check(batch.last == batcher.IsEpochComplete(), "only the pass's final modality batch is marked last");
        sizes.push_back(batch.size);
    }
    return sizes;
}

struct EpochPayload {
    std::vector<size_t> batch_sizes;
    std::vector<float> data;
    std::vector<float> labels;
};

EpochPayload CollectEpochPayload(cyxwiz::IBatcher& batcher) {
    EpochPayload payload;
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid(), "seeded modality batch should be valid");
        payload.batch_sizes.push_back(batch.size);

        const float* data = batch.data.ReadData<float>();
        payload.data.insert(payload.data.end(), data,
                            data + batch.data.NumElements());
        if (batch.labels.GetDataType() == cyxwiz::DataType::Int32) {
            const int32_t* classes = batch.labels.ReadData<int32_t>();
            for (size_t i = 0; i < batch.labels.NumElements(); ++i)
                payload.labels.push_back(static_cast<float>(classes[i]));
        } else {
            const float* labels = batch.labels.ReadData<float>();
            payload.labels.insert(payload.labels.end(), labels,
                                  labels + batch.labels.NumElements());
        }
    }
    return payload;
}

void CheckMatchingPayloads(const EpochPayload& first,
                           const EpochPayload& second,
                           const std::string& modality) {
    Check(first.batch_sizes == second.batch_sizes,
          modality + " matching seeds should reproduce batch boundaries");
    Check(first.data == second.data,
          modality + " matching seeds should reproduce sample order");
    Check(first.labels == second.labels,
          modality + " matching seeds should reproduce label order");
}

template <typename Batcher>
void CheckTrainOnlyDropLast(Batcher& batcher, const std::string& modality) {
    Check(batcher.GetNumSamples() == 3,
          modality + " should expose three Train samples");
    Check(batcher.SamplesIn(cyxwiz::BatcherPhase::Val) == 1,
          modality + " should expose one validation sample");
    Check(batcher.GetNumBatches() == 2,
          modality + " should keep its partial Train batch by default");
    Check(CollectBatchSizes(batcher) == std::vector<size_t>({2, 1}),
          modality + " should emit full then partial Train batches");

    batcher.SetDropLast(true);
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.Reset();
    Check(batcher.GetNumBatches() == 1,
          modality + " drop_last should floor the Train batch count");
    Check(CollectBatchSizes(batcher) == std::vector<size_t>({2}),
          modality + " drop_last should suppress the partial Train batch");

    batcher.SetPhase(cyxwiz::BatcherPhase::Val);
    batcher.Reset();
    Check(batcher.GetNumBatches() == 1,
          modality + " validation should retain its partial batch");
    Check(CollectBatchSizes(batcher) == std::vector<size_t>({1}),
          modality + " validation should emit its one-sample partial batch");
}

std::vector<size_t> RowIdsOfEpoch(cyxwiz::IBatcher& batcher) {
    std::vector<size_t> rows;
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        const auto batch = batcher.GetNextBatch();
        for (const int64_t id : batch.row_ids) rows.push_back(static_cast<size_t>(id));
    }
    return rows;
}

std::set<size_t> AsSet(const std::vector<size_t>& rows) { return {rows.begin(), rows.end()}; }

// The three parts (TOFIX178 1.5): disjoint, the whole set between them,
// each phase reads its own part, only Train shuffles, and the split does
// not move with the shuffle seed.
template <typename Batcher>
void CheckThreeParts(Batcher& batcher, Batcher& other_shuffle, size_t total, size_t train, size_t val,
                     size_t test, const std::string& modality) {
    using cyxwiz::BatcherPhase;
    Check(batcher.SamplesIn(BatcherPhase::Train) == train && batcher.SamplesIn(BatcherPhase::Val) == val &&
              batcher.SamplesIn(BatcherPhase::Test) == test,
          modality + " splits " + std::to_string(total) + " samples " + std::to_string(train) + " / " +
              std::to_string(val) + " / " + std::to_string(test));
    std::set<size_t> all;
    for (const auto phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test})
        for (const size_t row : batcher.Part(phase)) Check(all.insert(row).second, modality + " parts are disjoint");
    Check(all.size() == total, modality + " parts cover every sample");
    for (const auto phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
        batcher.SetPhase(phase);
        Check(batcher.GetNumSamples() == batcher.SamplesIn(phase), modality + " counts the phase's part");
        const auto rows = RowIdsOfEpoch(batcher);
        Check(AsSet(rows) == AsSet(batcher.Part(phase)) && rows.size() == batcher.SamplesIn(phase),
              modality + " reads the phase's own samples, each once");
        if (phase != BatcherPhase::Train)
            Check(rows == batcher.Part(phase) && RowIdsOfEpoch(batcher) == rows,
                  modality + " validation and test keep set order");
        Check(other_shuffle.Part(phase) == batcher.Part(phase), modality + " split does not follow the shuffle seed");
    }
    batcher.SetPhase(BatcherPhase::Train);
}

void TestImageThreeParts(const fs::path& root) {
    const auto image_root = root / "three_parts";
    for (int i = 0; i < 5; ++i) {
        WriteBmp24(image_root / "class_a" / ("a" + std::to_string(i) + ".bmp"), 200, static_cast<uint8_t>(i * 20), 0);
        WriteBmp24(image_root / "class_b" / ("b" + std::to_string(i) + ".bmp"), 0, static_cast<uint8_t>(i * 20), 200);
    }
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = image_root.string();
    entry.layout = 0;
    entry.num_images = 10;
    entry.num_classes = 2;
    cyxwiz::ImagePreprocessingConfig preprocessing;
    preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    preprocessing.target_width = 2;
    preprocessing.target_height = 2;
    const auto images = cyxwiz::PrepareImageSet(entry, cyxwiz::PreparedImageSpecFrom(preprocessing)).set;
    Check(images != nullptr, "the three-part images are prepared");
    const cyxwiz::SampleSplitSettings split{0.6f, 0.2f, 0.2f, true, 7};
    cyxwiz::ImageDatasetBatcher batcher(images, 3, split, true, 1);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::ImageDatasetBatcher other_shuffle(images, 3, split, true, 99);
    other_shuffle.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckThreeParts(batcher, other_shuffle, 10, 6, 2, 2, "ImageDatasetBatcher");
    // Stratified: each class keeps its share in every part; row_ids name files.
    for (const auto phase : {cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        size_t a = 0;
        for (const size_t row : batcher.Part(phase))
            a += batcher.Files().at(row).find("class_a") != std::string::npos ? 1 : 0;
        Check(a == 1, "a stratified part holds one image of each class");
    }
    // The same split seed gives the same parts.
    cyxwiz::ImageDatasetBatcher again(images, 3, split, true, 1);
    again.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(again.Part(cyxwiz::BatcherPhase::Test) == batcher.Part(cyxwiz::BatcherPhase::Test),
          "the same split seed gives the same test images");
}

void TestImageBatcher(const fs::path& root) {
    const auto image_root = root / "images";
    WriteBmp24(image_root / "class_a" / "a0.bmp", 255, 0, 0);
    WriteBmp24(image_root / "class_a" / "a1.bmp", 192, 32, 0);
    WriteBmp24(image_root / "class_b" / "b0.bmp", 0, 255, 0);
    WriteBmp24(image_root / "class_b" / "b1.bmp", 0, 192, 32);

    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = image_root.string();
    entry.layout = 0;
    entry.num_images = 4;
    entry.num_classes = 2;

    cyxwiz::ImagePreprocessingConfig preprocessing;
    preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    preprocessing.target_width = 2;
    preprocessing.target_height = 2;

    const auto images = cyxwiz::PrepareImageSet(entry, cyxwiz::PreparedImageSpecFrom(preprocessing)).set;
    Check(images != nullptr, "the images are prepared");
    cyxwiz::ImageDatasetBatcher batcher(images, 2, {0.75f, 0.25f, 0.0f, false, 17}, false, 17);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckTrainOnlyDropLast(batcher, "ImageDatasetBatcher");

    cyxwiz::ImageDatasetBatcher first_seeded(images, 2, {0.75f, 0.25f, 0.0f, false, 1701}, true, 1701);
    first_seeded.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::ImageDatasetBatcher second_seeded(images, 2, {0.75f, 0.25f, 0.0f, false, 1701}, true, 1701);
    second_seeded.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckMatchingPayloads(CollectEpochPayload(first_seeded),
                          CollectEpochPayload(second_seeded),
                          "ImageDatasetBatcher");

    // Each sample is the whole image decoded at the Resize size: a class
    // subfolder dataset used to decode at its 224x224 default, and the batcher
    // then kept only the top-left 2x2 corner, one colour of a two-tone image.
    const auto two_tone_root = root / "two_tone";
    WriteBmp24(two_tone_root / "class_a" / "t0.bmp", 255, 0, 0, true);
    WriteBmp24(two_tone_root / "class_b" / "t1.bmp", 0, 255, 0, true);
    cyxwiz::DataRegistry::ImageDatasetEntry two_tone;
    two_tone.folder_path = two_tone_root.string();
    two_tone.layout = 0;
    two_tone.num_images = 2;
    two_tone.num_classes = 2;
    cyxwiz::ImageDatasetBatcher whole_images(
        cyxwiz::PrepareImageSet(two_tone, cyxwiz::PreparedImageSpecFrom(preprocessing)).set, 2, {1.0f, 0.0f, 0.0f, false, 17}, false, 17);
    whole_images.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto batch = whole_images.GetNextBatch();
    Check(batch.size == 2, "ImageDatasetBatcher should emit both two-tone images");
    const float* pixels = batch.data.ReadData<float>();
    for (size_t i = 0; i < batch.size; ++i) {
        const float* sample = pixels + i * 2 * 2 * 3;
        const float* bottom_right = sample + 3 * 3;
        float difference = 0.0f;
        for (int c = 0; c < 3; ++c) difference += std::abs(sample[c] - bottom_right[c]);
        Check(difference > 1.5f,
              "ImageDatasetBatcher should keep both rows of a 2x2 image at Resize 2x2");
    }
}

// A 2x2 8-bit BMP with a grayscale palette (OpenCV reads it as one channel).
void WriteGrayBmp8(const fs::path& path, uint8_t value) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    const uint32_t palette = 256 * 4, row = 4, pixels = row * 2;
    out.put('B');
    out.put('M');
    WriteLe32(out, 14 + 40 + palette + pixels);
    WriteLe32(out, 0);
    WriteLe32(out, 14 + 40 + palette);
    WriteLe32(out, 40);
    WriteLe32(out, 2);
    WriteLe32(out, 2);
    WriteLe16(out, 1);
    WriteLe16(out, 8);
    for (int i = 0; i < 6; ++i) WriteLe32(out, i == 4 ? 256 : 0);
    for (int i = 0; i < 256; ++i) {
        for (int c = 0; c < 3; ++c) out.put(static_cast<char>(i));
        out.put(0);
    }
    for (int y = 0; y < 2; ++y) {
        out.put(static_cast<char>(value));
        out.put(static_cast<char>(value));
        out.put(0);
        out.put(0);
    }
}

void TestGrayscaleImages(const fs::path& root) {
    // Grayscale files are read as RGB: they used to stay one channel and the
    // batcher gave them all-zero samples.
    const auto gray_root = root / "gray";
    WriteGrayBmp8(gray_root / "class_a" / "g0.bmp", 128);
    WriteGrayBmp8(gray_root / "class_b" / "g1.bmp", 128);
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = gray_root.string();
    entry.layout = 0;
    entry.num_images = 2;
    entry.num_classes = 2;
    cyxwiz::ImagePreprocessingConfig preprocessing;
    preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    preprocessing.target_width = 2;
    preprocessing.target_height = 2;
    cyxwiz::ImageDatasetBatcher batcher(
        cyxwiz::PrepareImageSet(entry, cyxwiz::PreparedImageSpecFrom(preprocessing)).set, 2, {1.0f, 0.0f, 0.0f, false, 17}, false, 17);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto batch = batcher.GetNextBatch();
    Check(batch.size == 2, "both grayscale images form a batch");
    const float* pixels = batch.data.ReadData<float>();
    for (size_t i = 0; i < batch.size * 2 * 2 * 3; ++i) {
        Check(std::abs(pixels[i] - 128.0f / 255.0f) < 0.01f,
              "a grayscale pixel 128 reads as 0.5 in each of R, G, B");
    }

    // A 16-bit file scales by 65535, not 255.
    const auto pgm = root / "gray16.pgm";
    {
        std::ofstream out(pgm, std::ios::binary);
        out << "P5\n1 1\n65535\n";
        out.put(static_cast<char>(0x80));
        out.put(0);
    }
    std::vector<float> data;
    int width = 0, height = 0, channels = 0;
    Check(cyxwiz::ImageUtils::LoadImage(pgm.string(), data, width, height, channels) && channels == 3 &&
              data.size() == 3 && std::abs(data[0] - 32768.0f / 65535.0f) < 0.001f,
          "a 16-bit grayscale pixel 32768 reads as 0.5 in R, G, B");
}

void TestAudioBatcher(const fs::path& root) {
    const auto audio_root = root / "audio";
    WriteMonoWav16(audio_root / "class_a" / "a0.wav", MakeWave(0), 8000);
    WriteMonoWav16(audio_root / "class_a" / "a1.wav", MakeWave(1), 8000);
    WriteMonoWav16(audio_root / "class_b" / "b0.wav", MakeWave(2), 8000);
    WriteMonoWav16(audio_root / "class_b" / "b1.wav", MakeWave(3), 8000);

    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = audio_root.string();
    entry.labeled_subdirs = true;
    entry.target_sr = 8000;
    entry.max_duration = 0.016f;
    cyxwiz::LoadAudioManifest(entry);

    // Without a feature node the model reads the raw waveform: [clips, samples,
    // 1], each clip's own samples its length, the values the recording's.
    {
        cyxwiz::AudioDatasetBatcher raw(entry, cyxwiz::AudioPreprocessingConfig{}, 2,
                                        {0.75f, 0.25f, 0.0f, false, 19}, false, 19);
        raw.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        Check(raw.FeatureShape().error.empty() && raw.FeatureShape().frames == 128 && raw.FeatureShape().bins == 1,
              "AudioDatasetBatcher without a feature node: the input is [128 samples, 1]");
        const cyxwiz::Batch batch = raw.GetNextBatch();
        bool exact = batch.size == 2 && batch.data.Shape() == std::vector<size_t>{2, 128, 1} &&
                     batch.lengths.NumElements() == 2;
        if (exact) {
            const float* values = batch.data.ReadData<float>();
            const int32_t* lengths = batch.lengths.ReadData<int32_t>();
            for (size_t c = 0; c < 2; ++c) {
                const std::string name = raw.SourceSampleName(batch.row_ids[c]);
                const int offset = (name[0] == 'a' ? 0 : 2) + (name[1] - '0');
                const auto wave = MakeWave(offset);
                exact = exact && lengths[c] == 128;
                for (size_t t = 0; t < 128; ++t)
                    exact = exact && values[c * 128 + t] == static_cast<float>(wave[t]) / 32768.0f;
            }
        }
        Check(exact, "AudioDatasetBatcher without a feature node gives each clip's own samples, as decoded");
    }
    // Masks are in bins and frames: without a feature node they are refused, by name.
    std::string refusal;
    try {
        cyxwiz::AudioPreprocessingConfig masked;
        masked.has_augmentation = true;
        masked.augmentation.gain_probability = 0.0f;
        masked.augmentation.noise_probability = 0.0f;
        cyxwiz::AudioDatasetBatcher refused(entry, masked, 2, {0.75f, 0.25f, 0.0f, false, 19}, false, 19);
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal.find(cyxwiz::kAudioMasksNeedFeaturesMessage) != std::string::npos,
          "AudioDatasetBatcher refuses masks without a feature node (" + refusal + ")");
    // Gain and noise alone run on the waveform.
    try {
        cyxwiz::AudioPreprocessingConfig waves;
        waves.has_augmentation = true;
        waves.augmentation.freq_mask_probability = 0.0f;
        waves.augmentation.time_mask_probability = 0.0f;
        cyxwiz::AudioDatasetBatcher gain(entry, waves, 2, {0.75f, 0.25f, 0.0f, false, 19}, false, 19);
        gain.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        const cyxwiz::Batch batch = gain.GetNextBatch();
        Check(batch.data.Shape() == std::vector<size_t>{2, 128, 1},
              "gain and noise run on the raw waveform with no feature node");
    } catch (const std::exception& e) {
        Check(false, std::string("gain and noise on the raw waveform: ") + e.what());
    }

    cyxwiz::AudioPreprocessingConfig preprocessing;
    preprocessing.has_feature_node = true;
    preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    preprocessing.spec.n_fft = 16;
    preprocessing.spec.hop_length = 8;
    cyxwiz::AudioDatasetBatcher batcher(
        entry, preprocessing, 2, {0.75f, 0.25f, 0.0f, false, 19}, false, 19);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckTrainOnlyDropLast(batcher, "AudioDatasetBatcher");

    cyxwiz::AudioDatasetBatcher first_seeded(
        entry, preprocessing, 2, {0.75f, 0.25f, 0.0f, false, 1901}, true, 1901);
    first_seeded.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::AudioDatasetBatcher second_seeded(
        entry, preprocessing, 2, {0.75f, 0.25f, 0.0f, false, 1901}, true, 1901);
    second_seeded.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckMatchingPayloads(CollectEpochPayload(first_seeded),
                          CollectEpochPayload(second_seeded),
                          "AudioDatasetBatcher");

    // A test part (TOFIX178 1.5): it used to be dropped, and Test read Train.
    const cyxwiz::SampleSplitSettings split{0.5f, 0.0f, 0.5f, true, 23};
    cyxwiz::AudioDatasetBatcher three(entry, preprocessing, 2, split, true, 1);
    three.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::AudioDatasetBatcher other_shuffle(entry, preprocessing, 2, split, true, 77);
    other_shuffle.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckThreeParts(three, other_shuffle, 4, 2, 0, 2, "AudioDatasetBatcher");

    // A dataset wired as the whole validation part (0 / 1 / 0): every clip
    // is validation, none trains.
    const cyxwiz::SampleSplitSettings whole_val{0.0f, 1.0f, 0.0f, false, 23};
    cyxwiz::AudioDatasetBatcher wired(entry, preprocessing, 2, whole_val, true, 1);
    wired.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::AudioDatasetBatcher wired_other(entry, preprocessing, 2, whole_val, true, 77);
    wired_other.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckThreeParts(wired, wired_other, 4, 0, 4, 0, "AudioDatasetBatcher wired as validation");

    // The Audio Augmentation node is for training clips only: validation
    // reads each clip as it is, bit for bit (it used to be noised too).
    cyxwiz::AudioPreprocessingConfig augmented = preprocessing;
    augmented.has_augmentation = true;
    augmented.augmentation.gain_probability = 1.0f;
    augmented.augmentation.noise_probability = 1.0f;
    augmented.augmentation.freq_mask_probability = 1.0f;
    augmented.augmentation.time_mask_probability = 1.0f;
    const cyxwiz::SampleSplitSettings halves{0.5f, 0.5f, 0.0f, false, 23};
    const auto read_part = [&](const cyxwiz::AudioPreprocessingConfig& config, cyxwiz::BatcherPhase phase) {
        cyxwiz::AudioDatasetBatcher reader(entry, config, 4, halves, false, 23);
        reader.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        reader.SetPhase(phase);
        reader.Reset();
        const auto batch = reader.GetNextBatch();
        const float* values = batch.data.ReadData<float>();
        return std::vector<float>(values, values + batch.data.NumElements());
    };
    const auto clean_val = read_part(preprocessing, cyxwiz::BatcherPhase::Val);
    Check(!clean_val.empty() && read_part(augmented, cyxwiz::BatcherPhase::Val) == clean_val,
          "AudioDatasetBatcher does not augment validation clips");
    {
        // Test clips too, and the per-bin Normalize fit reads the Train clips
        // unaugmented: the same statistics with and without the node.
        const cyxwiz::SampleSplitSettings thirds{0.5f, 0.25f, 0.25f, false, 23};
        const auto read_test = [&](const cyxwiz::AudioPreprocessingConfig& config) {
            cyxwiz::AudioDatasetBatcher reader(entry, config, 4, thirds, false, 23);
            cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
            transform.normalize = true;
            transform.statistics = "per_bin";
            reader.SetRoleTransform(transform);
            reader.PrepareFittedSteps({}, true);
            reader.SetPhase(cyxwiz::BatcherPhase::Test);
            reader.Reset();
            const auto batch = reader.GetNextBatch();
            const float* values = batch.data.ReadData<float>();
            return std::pair{std::vector<float>(values, values + batch.data.NumElements()), *reader.BinStatistics()};
        };
        const auto [clean_test, clean_fit] = read_test(preprocessing);
        const auto [augmented_test, augmented_fit] = read_test(augmented);
        Check(!clean_test.empty() && augmented_test == clean_test, "AudioDatasetBatcher does not augment test clips");
        Check(clean_fit.frames > 0 && augmented_fit.mean == clean_fit.mean && augmented_fit.std == clean_fit.std &&
                  augmented_fit.frames == clean_fit.frames,
              "the per-bin Normalize statistics are fitted on the Train clips unaugmented");
    }
    Check(read_part(augmented, cyxwiz::BatcherPhase::Train) != read_part(preprocessing, cyxwiz::BatcherPhase::Train),
          "AudioDatasetBatcher still augments training clips");

    // Clips by number (TOFIX178 6.0b, Local Debug's picked sample): a clip as
    // validation reads it, even from a training clip of an augmented graph,
    // with its part.
    cyxwiz::AudioDatasetBatcher picker(entry, augmented, 4, halves, false, 23);
    picker.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto& val_part = picker.Part(cyxwiz::BatcherPhase::Val);
    Check(!val_part.empty(), "the audio split has a validation clip");
    const size_t sample_dim = picker.FeatureShape().frames * picker.FeatureShape().bins;
    for (size_t clip = 0; clip < 4; ++clip) {
        const auto picked = picker.GetSourceSamples({clip});
        Check(picked && picked->size == 1 && picked->data.NumElements() == sample_dim,
              "an audio clip is picked by number");
        const auto part = picker.SourceSamplePart(clip);
        const auto& members = picker.Part(part ? *part : cyxwiz::BatcherPhase::Train);
        Check(part && std::find(members.begin(), members.end(), clip) != members.end(),
              "a picked clip names its part");
        const auto again = picker.GetSourceSamples({clip});
        const float* first = picked->data.ReadData<float>();
        const float* second = again->data.ReadData<float>();
        Check(std::vector<float>(first, first + sample_dim) == std::vector<float>(second, second + sample_dim),
              "a picked clip is read without augmentation");
    }
    // The unshuffled validation batch starts with the part's first clip.
    const auto picked_val = picker.GetSourceSamples({val_part.front()});
    const float* picked_values = picked_val->data.ReadData<float>();
    Check(std::vector<float>(picked_values, picked_values + sample_dim) ==
              std::vector<float>(clean_val.begin(), clean_val.begin() + static_cast<std::ptrdiff_t>(sample_dim)),
          "a picked validation clip equals the validation batch's clip");
    bool past_refused = false;
    try {
        picker.GetSourceSamples({4});
    } catch (const std::out_of_range&) {
        past_refused = true;
    }
    Check(past_refused, "a clip past the dataset is past_refused");
}

} // namespace

// Normalize's one rule for a std of 0 (normalize_divisor.h): the image and
// audio batchers divide by 1 and still subtract the mean, as the helper that
// scales raw rows outside training (model_input_normalization.h) does.
void CheckScaledAlike(const std::optional<cyxwiz::Batch>& got, const cyxwiz::Tensor& want, const std::string& what) {
    Check(got && got->data.NumElements() == want.NumElements() && want.NumElements() > 0, what + ": the same rows");
    const float* g = got->data.ReadData<float>();
    const float* w = want.ReadData<float>();
    for (size_t i = 0; i < want.NumElements(); ++i)
        Check(std::fabs(g[i] - w[i]) <= 1e-5f * std::max(1.0f, std::fabs(w[i])),
              what + ": value " + std::to_string(i) + " is " + std::to_string(g[i]) + ", the helper gives " +
                  std::to_string(w[i]));
}

void TestNormalizeStdZero(const fs::path& root) {
    const auto image_root = root / "std_zero_images";
    for (int i = 0; i < 2; ++i) {
        WriteBmp24(image_root / "class_a" / ("a" + std::to_string(i) + ".bmp"), 200, static_cast<uint8_t>(i * 40), 10);
        WriteBmp24(image_root / "class_b" / ("b" + std::to_string(i) + ".bmp"), 10, static_cast<uint8_t>(i * 40), 200);
    }
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = image_root.string();
    entry.layout = 0;
    entry.num_images = 4;
    entry.num_classes = 2;
    cyxwiz::ImagePreprocessingConfig preprocessing;
    preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    preprocessing.target_width = 2;
    preprocessing.target_height = 2;
    const auto images = cyxwiz::PrepareImageSet(entry, cyxwiz::PreparedImageSpecFrom(preprocessing)).set;
    Check(images != nullptr, "the std 0 images are prepared");
    const cyxwiz::SampleSplitSettings all_train{1.0f, 0.0f, 0.0f, false, 7};
    const std::vector<size_t> items = {0, 1, 2, 3};
    cyxwiz::ImageDatasetBatcher raw(images, 4, all_train, false, 7);
    raw.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto raw_batch = raw.GetSourceSamples(items);
    Check(raw_batch.has_value(), "the images are read raw");

    cyxwiz::GraphPreprocessingConfig flat;
    flat.has_normalization = true;
    flat.norm_mean = 0.5f;
    flat.norm_std = 0.0f;
    cyxwiz::ImageDatasetBatcher one_pair(images, 4, all_train, false, 7);
    one_pair.SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::ClassIndexTargets(), flat.norm_mean, flat.norm_std));
    CheckScaledAlike(one_pair.GetSourceSamples(items), cyxwiz::NormalizeModelInput(raw_batch->data, flat, {2, 2, 3}),
                     "images, std 0");

    cyxwiz::GraphPreprocessingConfig channels;
    channels.has_normalization = true;
    channels.norm_channel_mean = {0.1f, 0.2f, 0.3f};
    channels.norm_channel_std = {0.5f, 0.0f, 2.0f};
    cyxwiz::ImageDatasetBatcher per_channel(images, 4, all_train, false, 7);
    cyxwiz::RoleTransform channel_pairs = cyxwiz::test::ClassIndexTargets();
    channel_pairs.normalize = true;
    channel_pairs.statistics = "per_channel";
    channel_pairs.channel_mean = channels.norm_channel_mean;
    channel_pairs.channel_std = channels.norm_channel_std;
    per_channel.SetRoleTransform(channel_pairs);
    CheckScaledAlike(per_channel.GetSourceSamples(items),
                     cyxwiz::NormalizeModelInput(raw_batch->data, channels, {2, 2, 3}), "images, a channel's std 0");

    const auto audio_root = root / "std_zero_audio";
    WriteMonoWav16(audio_root / "class_a" / "a0.wav", MakeWave(0), 8000);
    WriteMonoWav16(audio_root / "class_b" / "b0.wav", MakeWave(2), 8000);
    cyxwiz::DataRegistry::AudioDatasetEntry clips;
    clips.folder_path = audio_root.string();
    clips.labeled_subdirs = true;
    clips.target_sr = 8000;
    clips.max_duration = 0.016f;
    cyxwiz::LoadAudioManifest(clips);
    cyxwiz::AudioPreprocessingConfig features;
    features.has_feature_node = true;
    features.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    features.spec.sample_rate = 8000;
    features.spec.n_fft = 16;
    features.spec.hop_length = 8;
    const cyxwiz::SampleSplitSettings all_clips{1.0f, 0.0f, 0.0f, false, 19};
    cyxwiz::AudioDatasetBatcher raw_audio(clips, features, 2, all_clips, false, 19);
    raw_audio.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto raw_clips = raw_audio.GetSourceSamples({0, 1});
    Check(raw_clips.has_value(), "the clips are read raw");
    flat.norm_mean = 0.25f;
    cyxwiz::AudioDatasetBatcher audio(clips, features, 2, all_clips, false, 19);
    audio.SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::ClassIndexTargets(), flat.norm_mean, flat.norm_std));
    CheckScaledAlike(audio.GetSourceSamples({0, 1}), cyxwiz::NormalizeModelInput(raw_clips->data, flat, {}),
                     "audio, std 0");
}

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_modality_batcher_drop_last")) return 1;
    const auto root = fs::temp_directory_path() /
        "cyxwiz_modality_batcher_drop_last";
    fs::remove_all(root);
    fs::create_directories(root);

    TestImageBatcher(root);
    TestImageThreeParts(root);
    TestGrayscaleImages(root);
    TestAudioBatcher(root);
    TestNormalizeStdZero(root);

    fs::remove_all(root);
    std::cout << "Image/audio batch-boundary and seed contracts passed\n";
    return 0;
}
