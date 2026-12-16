#include "oracle/oracle_test.h"
#include "role_transform_test_util.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/image_dataset_batcher.h"
#include "../src/core/image_utils.h"
#include "../src/core/training_trace_collector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

// Clips that cannot be read are never trained on (TOFIX223 0.12): a folder
// where no clip decodes is refused with the reason, and a corrupt clip among
// good ones is left out of its batch instead of entering it as zeros with its
// label.
void TestAudioUnreadableClips(const fs::path& root) {
    const auto write_corrupt = [](const fs::path& path) {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        out << "RIFF this is not a wave file at all";
    };
    cyxwiz::AudioPreprocessingConfig preprocessing;
    preprocessing.has_feature_node = true;
    preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    preprocessing.n_fft = 16;
    preprocessing.hop_length = 8;
    const cyxwiz::SampleSplitSettings all_train{1.0f, 0.0f, 0.0f, false, 23};

    const auto none_root = root / "audio_unreadable";
    write_corrupt(none_root / "class_a" / "a0.wav");
    write_corrupt(none_root / "class_b" / "b0.wav");
    cyxwiz::DataRegistry::AudioDatasetEntry none;
    none.folder_path = none_root.string();
    none.labeled_subdirs = true;
    none.target_sr = 8000;
    none.max_duration = 0.016f;
    none.num_classes = 2;
    cyxwiz::AudioDatasetBatcher refused(none, preprocessing, 2, all_train, false, 0, 19);
    refused.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(refused.GetNumSamples() == 0 && refused.LoadError().find("could be read") != std::string::npos,
          "a folder where no clip decodes is refused with the reason (got " +
              std::to_string(refused.GetNumSamples()) + " samples, '" + refused.LoadError() + "')");

    const auto mixed_root = root / "audio_mixed";
    WriteMonoWav16(mixed_root / "class_a" / "a0.wav", MakeWave(0), 8000);
    WriteMonoWav16(mixed_root / "class_a" / "a1.wav", MakeWave(1), 8000);
    write_corrupt(mixed_root / "class_b" / "b0.wav");
    WriteMonoWav16(mixed_root / "class_b" / "b1.wav", MakeWave(3), 8000);
    cyxwiz::DataRegistry::AudioDatasetEntry mixed;
    mixed.folder_path = mixed_root.string();
    mixed.labeled_subdirs = true;
    mixed.target_sr = 8000;
    mixed.max_duration = 0.016f;
    mixed.num_classes = 2;
    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    auto settings = trace.GetSettings();
    settings.persist_enabled = false;
    trace.Configure(settings);
    for (const int workers : {0, 2}) {
        cyxwiz::AudioDatasetBatcher batcher(mixed, preprocessing, 4, all_train, false, workers, 19);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));
        batcher.SetFlatten(true);
        batcher.Reset();
        const auto batch = batcher.GetNextBatch();
        bool corrupt_used = false;
        for (const int64_t row : batch.row_ids)
            corrupt_used = corrupt_used || batcher.SourceSampleName(static_cast<size_t>(row)) == "b0.wav";
        Check(batch.size == 3 && batch.row_ids.size() == 3 && !corrupt_used,
              "workers " + std::to_string(workers) + ": the corrupt clip is left out of the batch (size " +
                  std::to_string(batch.size) + ")");
        Check(batch.labels.Shape() == std::vector<size_t>({3, 2}) && batch.data.Shape().front() == 3,
              "workers " + std::to_string(workers) + ": data and labels hold the three readable clips");

        const size_t bins = static_cast<size_t>(batcher.GetFeatureRows());
        const size_t frames = static_cast<size_t>(batcher.GetFeatureCols());
        Check(batch.data.Shape() == std::vector<size_t>{3, bins * frames}, "flattened clip width");
        batcher.SetFlatten(false);
        batcher.SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::OneHotTargets(2), 0.25f, 2.0f));
        batcher.Reset();
        trace.StartRun("audio-compact-batch");
        const auto shaped = batcher.GetNextBatch();
        trace.FinishRun("completed");
        Check(shaped.data.Shape() == std::vector<size_t>{3, bins, frames} &&
                  shaped.row_ids == batch.row_ids && shaped.labels.Shape() == batch.labels.Shape(),
              "structured and flat audio batches retain the same rows");
        const auto* flat = batch.data.ReadData<float>();
        const auto* values = shaped.data.ReadData<float>();
        for (size_t i = 0; i < shaped.data.NumElements(); ++i)
            Check(std::abs(values[i] - (flat[i] - 0.25f) / 2.0f) < 1e-6f, "Normalize follows each clip's z-score");
        const auto* labels = shaped.labels.ReadData<float>();
        for (size_t i = 0; i < shaped.size; ++i) {
            const auto name = batcher.SourceSampleName(static_cast<size_t>(shaped.row_ids[i]));
            Check(labels[2 * i + (name == "b1.wav" ? 1 : 0)] == 1.0f, "each label follows its readable clip");
        }
        const auto summary = trace.Snapshot();
        uint64_t uploads = 0;
        for (const auto& group : summary.host_upload_groups) {
            if (group.category != "AudioDatasetBatcher" || group.operation != "features") continue;
            uploads += group.event_count;
            Check(group.shape == shaped.data.Shape() && group.bytes == shaped.data.NumBytes() &&
                      group.reason == "batch" && group.dtype == "float32" && group.layout == "row_major",
                  "the trace counts exactly the readable float32 features");
        }
        Check(uploads == 1, "one feature upload per compacted audio batch");

        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));
        batcher.Reset();
        const auto restored = batcher.GetNextBatch();
        Check(restored.row_ids == batch.row_ids && restored.data.NumElements() == batch.data.NumElements() &&
                  std::equal(flat, flat + batch.data.NumElements(), restored.data.ReadData<float>()),
              "removing Normalize restores the original standardized clip values");
    }

    // Items by number (Local Debug, layer snapshots) come back all or not at
    // all: a batch without the corrupt clip would show the next clips under
    // the names asked for.
    cyxwiz::AudioDatasetBatcher by_number(mixed, preprocessing, 4, all_train, false, 0, 19);
    by_number.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    size_t corrupt = by_number.SourceSampleCount();
    for (size_t i = 0; i < by_number.SourceSampleCount(); ++i)
        if (by_number.SourceSampleName(i) == "b0.wav") corrupt = i;
    Check(corrupt < by_number.SourceSampleCount(), "the corrupt clip has a number");
    std::vector<size_t> all;
    for (size_t i = 0; i < by_number.SourceSampleCount(); ++i) all.push_back(i);
    std::string refusal;
    try {
        (void)by_number.GetSourceSamples(all);
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal.find("b0.wav") != std::string::npos,
          "items by number that include an unreadable clip are refused, naming it (got '" + refusal + "')");
    Check(corrupt > 0, "a readable clip precedes the corrupt clip in the sorted fixture");
    size_t taken = 99;
    refusal.clear();
    try {
        (void)cyxwiz::GetSourceSampleRange(by_number, corrupt - 1, 2, &taken);
    } catch (const std::runtime_error& e) {
        refusal = e.what();
    }
    Check(taken == 0 && refusal.find("b0.wav") != std::string::npos,
          "a range reports an unreadable second clip instead of silently returning the first");
    const size_t good = 0;
    const auto one = by_number.GetSourceSamples({good});
    Check(one && one->size == 1, "a readable clip by number still comes back");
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
    entry.num_samples = 4;
    entry.num_classes = 2;

    // Without a feature node the batcher refuses rather than invent features.
    cyxwiz::AudioPreprocessingConfig no_features;
    cyxwiz::AudioDatasetBatcher refused(entry, no_features, 2, {0.75f, 0.25f, 0.0f, false, 19}, false, 0, 19);
    refused.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(refused.GetNumSamples() == 0 && refused.GetFeatureRows() == 0,
          "AudioDatasetBatcher refuses audio without a feature node");

    cyxwiz::AudioPreprocessingConfig preprocessing;
    preprocessing.has_feature_node = true;
    preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    preprocessing.n_fft = 16;
    preprocessing.hop_length = 8;
    cyxwiz::AudioDatasetBatcher batcher(
        entry, preprocessing, 2, {0.75f, 0.25f, 0.0f, false, 19}, false, 0, 19);
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckTrainOnlyDropLast(batcher, "AudioDatasetBatcher");

    cyxwiz::AudioDatasetBatcher first_seeded(
        entry, preprocessing, 2, {0.75f, 0.25f, 0.0f, false, 1901}, true, 0, 1901);
    first_seeded.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::AudioDatasetBatcher second_seeded(
        entry, preprocessing, 2, {0.75f, 0.25f, 0.0f, false, 1901}, true, 0, 1901);
    second_seeded.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckMatchingPayloads(CollectEpochPayload(first_seeded),
                          CollectEpochPayload(second_seeded),
                          "AudioDatasetBatcher");

    // A test part (TOFIX178 1.5): it used to be dropped, and Test read Train.
    const cyxwiz::SampleSplitSettings split{0.5f, 0.0f, 0.5f, true, 23};
    cyxwiz::AudioDatasetBatcher three(entry, preprocessing, 2, split, true, 0, 1);
    three.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::AudioDatasetBatcher other_shuffle(entry, preprocessing, 2, split, true, 0, 77);
    other_shuffle.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckThreeParts(three, other_shuffle, 4, 2, 0, 2, "AudioDatasetBatcher");

    // A dataset wired as the whole validation part (0 / 1 / 0): every clip
    // is validation, none trains.
    const cyxwiz::SampleSplitSettings whole_val{0.0f, 1.0f, 0.0f, false, 23};
    cyxwiz::AudioDatasetBatcher wired(entry, preprocessing, 2, whole_val, true, 0, 1);
    wired.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::AudioDatasetBatcher wired_other(entry, preprocessing, 2, whole_val, true, 0, 77);
    wired_other.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    CheckThreeParts(wired, wired_other, 4, 0, 4, 0, "AudioDatasetBatcher wired as validation");

    // The AudioAugmentation node's noise is for training clips only:
    // validation reads each clip as it is (it used to be noised too).
    cyxwiz::AudioPreprocessingConfig augmented = preprocessing;
    augmented.has_augmentation = true;
    augmented.noise_level = 0.5f;
    const cyxwiz::SampleSplitSettings halves{0.5f, 0.5f, 0.0f, false, 23};
    const auto read_part = [&](const cyxwiz::AudioPreprocessingConfig& config, cyxwiz::BatcherPhase phase) {
        cyxwiz::AudioDatasetBatcher reader(entry, config, 4, halves, false, 0, 23);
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
    Check(read_part(augmented, cyxwiz::BatcherPhase::Train) != read_part(preprocessing, cyxwiz::BatcherPhase::Train),
          "AudioDatasetBatcher still augments training clips");

    // Clips by number (TOFIX178 6.0b, Local Debug's picked sample): a clip as
    // validation reads it, even from a training clip of an augmented graph,
    // with its part.
    cyxwiz::AudioDatasetBatcher picker(entry, augmented, 4, halves, false, 0, 23);
    picker.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto& val_part = picker.Part(cyxwiz::BatcherPhase::Val);
    Check(!val_part.empty(), "the audio split has a validation clip");
    const size_t sample_dim = static_cast<size_t>(picker.GetFeatureRows() * picker.GetFeatureCols());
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
    TestAudioUnreadableClips(root);

    fs::remove_all(root);
    std::cout << "Image/audio batch-boundary and seed contracts passed\n";
    return 0;
}
