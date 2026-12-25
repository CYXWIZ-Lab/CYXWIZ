// Delta features on the Spectrogram, Mel Spectrogram and MFCC nodes (TOFIX251
// 251.10c): torchaudio's compute_deltas over each clip's own frames, appended
// after the feature's values (the delta-deltas after those), before Normalize.
// Checked here: the compiled shape and the refusals; a node saved without the
// setting computes as before; the blocks are the feature, cyxwiz::audio's
// ComputeDeltas of it and of that, bit for bit, with each clip's own frames
// (the last frame repeated is its own, never the padding; 0 after its frames),
// in a padded batch as alone, in Head as in Whole clips; Per clip Normalize
// scales each block by its own statistics (the feature's block bit for bit as
// without deltas); a gain of g dB on dB features moves only the feature's
// block and a per-clip Normalize removes it; frequency masks are drawn over the
// feature's bins and set at the same bins of every block, time masks over every
// bin; Local Debug's sample and the Data Input frame line read the wider
// features; a graph with deltas trains.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_augmentation.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace cyxwiz::test::audio_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "audio_deltas";

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

// Rows first .. first + count - 1 of features (bins, frames, clips).
af::array Block(const af::array& features, dim_t first, dim_t count) {
    return features(af::seq(static_cast<double>(first), static_cast<double>(first + count - 1)), af::span, af::span);
}

cyxwiz::TrainingConfiguration CompiledWith(const Params& feature, T type = T::MFCC) {
    return Compile(AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}, feature, type));
}

void TestCompile() {
    std::cout << "the compiled shape and the refusals\n";
    const auto width = [](const Params& feature, T type = T::MFCC) {
        const auto config = CompiledWith(feature, type);
        return config.is_valid && config.input_shape.size() == 2 && config.input_shape[0] == kFrames
                   ? static_cast<int>(config.input_shape[1])
                   : -1;
    };
    Check(width({{"n_mfcc", "5"}}) == 5 && width({{"n_mfcc", "5"}, {"deltas", "none"}}) == 5,
          "no deltas: [frames, n_mfcc] as before");
    Check(width({{"n_mfcc", "5"}, {"deltas", "delta"}}) == 10, "delta: twice the values");
    Check(width({{"n_mfcc", "13"}, {"n_mels", "26"}, {"deltas", "delta_delta"}}) == 39, "delta and delta-delta: 13 MFCCs give 39 values");
    Check(width({{"deltas", "delta_delta"}}, T::MelSpectrogram) == static_cast<int>(3 * kMels),
          "a Mel Spectrogram's bands with both: three times");
    Check(width({{"deltas", "delta"}}, T::Spectrogram) == 2 * 129, "a Spectrogram's 129 bins (n_fft 256) with deltas");

    // A node saved before the setting existed holds neither parameter.
    Graph old = AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}, {{"n_mfcc", "5"}}, T::MFCC);
    for (auto& node : old.nodes)
        if (node.type == T::MFCC) node.parameters.erase("deltas"), node.parameters.erase("delta_win_length");
    const auto older = Compile(old);
    Check(older.is_valid && older.audio_preprocessing.deltas == cyxwiz::AudioDeltas::None &&
              older.input_shape == std::vector<size_t>({kFrames, 5}),
          "a node without the setting has no deltas");

    for (const auto& [value, why] : std::vector<std::pair<std::string, std::string>>{
             {"4", "an even window"}, {"1", "a window of 1"}, {"101", "a window over 99"}, {"five", "a word"}}) {
        const auto config = CompiledWith({{"deltas", "delta"}, {"delta_win_length", value}});
        Check(!config.is_valid && Has(ErrorsOf(config), "delta_win_length must be an odd whole number from 3 to 99, not '" + value + "'"),
              why + " is refused by name: " + ErrorsOf(config));
    }
    const auto word = CompiledWith({{"deltas", "triple"}});
    Check(!word.is_valid && Has(ErrorsOf(word), "deltas must be none, delta or delta_delta, not 'triple'"),
          "an unknown deltas word is refused: " + ErrorsOf(word));
    const auto none_window = CompiledWith({{"deltas", "none"}, {"delta_win_length", "4"}});
    Check(!none_window.is_valid, "the window is checked even without deltas (the node holds it)");
}

// Two clips of 2000 and 1200 samples in one batch of 2000.
struct PaddedBatch {
    std::vector<float> waves;
    std::vector<int32_t> lengths{2000, 1200};
    std::vector<float> short_clip;
};

PaddedBatch MakeBatch() {
    PaddedBatch b;
    const std::vector<float> a = cyxwiz::test::Tone(2000, 600.0, kRate, 0.3);
    b.short_clip = cyxwiz::test::Tone(1200, 1700.0, kRate, 0.6);
    for (size_t i = 0; i < b.short_clip.size(); ++i) b.short_clip[i] += 0.2f * static_cast<float>(std::sin(0.013 * i * i));
    b.waves.assign(4000, 0.0f);
    std::copy(a.begin(), a.end(), b.waves.begin());
    std::copy(b.short_clip.begin(), b.short_clip.end(), b.waves.begin() + 2000);
    return b;
}

void TestBlocks() {
    std::cout << "the blocks: the feature, its deltas, their deltas\n";
    const PaddedBatch b = MakeBatch();
    const cyxwiz::Tensor batch({2, 2000}, b.waves.data());
    for (const T type : {T::MFCC, T::MelSpectrogram, T::Spectrogram}) {
        for (const int window : {5, 9}) {
            const Params plain_params = type == T::MFCC ? Params{{"n_mfcc", "6"}} : Params{};
            Params with = plain_params;
            with["deltas"] = "delta_delta";
            with["delta_win_length"] = std::to_string(window);
            const auto plain = CompiledWith(plain_params, type), deltas = CompiledWith(with, type);
            if (!plain.is_valid || !deltas.is_valid) {
                Check(false, "compiles: " + ErrorsOf(plain) + ErrorsOf(deltas));
                continue;
            }
            std::vector<int32_t> own, own_plain;
            const af::array p = cyxwiz::ComputeAudioFeatures(batch, b.lengths, kRate, plain.audio_preprocessing, own_plain);
            const af::array f = cyxwiz::ComputeAudioFeatures(batch, b.lengths, kRate, deltas.audio_preprocessing, own);
            const dim_t base = p.dims(0);
            const af::array lengths(2, own.data());
            const af::array d1 = cyxwiz::audio::ComputeDeltas(p, lengths, window);
            const af::array d2 = cyxwiz::audio::ComputeDeltas(d1, lengths, window);
            const std::string name = std::string(type == T::MFCC ? "MFCC" : type == T::Spectrogram ? "Spectrogram" : "Mel") +
                                     " window " + std::to_string(window);
            Check(f.dims(0) == 3 * base && f.dims(1) == p.dims(1) && own == own_plain && own[1] < p.dims(1),
                  name + ": three blocks of the feature's width, the same frames");
            Check(Host(Block(f, 0, base)) == Host(p) && Host(Block(f, base, base)) == Host(d1) &&
                      Host(Block(f, 2 * base, base)) == Host(d2),
                  name + ": the feature, ComputeDeltas of it and of that over each clip's own frames, bit for bit");

            // The short clip alone: its frames are the same as in the batch, 0 after them.
            std::vector<int32_t> alone_frames;
            const af::array alone = cyxwiz::ComputeAudioFeatures(cyxwiz::Tensor({1, b.short_clip.size()}, b.short_clip.data()),
                                                                 {1200}, kRate, deltas.audio_preprocessing, alone_frames);
            const std::vector<float> a = Host(alone), in_batch = Host(f(af::span, af::span, 1));
            const auto bins = static_cast<size_t>(f.dims(0)), frames = static_cast<size_t>(f.dims(1));
            const auto own_short = static_cast<size_t>(own[1]);
            double worst = 0.0, largest = 0.0, after = 0.0;
            for (size_t t = 0; t < frames; ++t)
                for (size_t bin = 0; bin < bins; ++bin) {
                    const double v = in_batch[t * bins + bin];
                    if (t < own_short) {
                        worst = std::max(worst, std::fabs(v - a[t * bins + bin]));
                        largest = std::max(largest, std::fabs(static_cast<double>(a[t * bins + bin])));
                    } else {
                        after = std::max(after, std::fabs(v));
                    }
                }
            Check(alone_frames.at(0) == own[1] && worst <= 1e-5 * std::max(1.0, largest) && after == 0.0,
                  name + ": the short clip's frames and deltas are its own alone, 0 after them (error " +
                      std::to_string(worst) + ")");
        }
    }
}

// Eight recordings, 0.2 s to 0.55 s, in two classes; float samples times
// 10^(gain_db / 20).
Entry WriteSet(const fs::path& folder, cyxwiz::AudioClipMode mode, float gain_db = 0.0f) {
    const float scale = std::pow(10.0f, gain_db / 20.0f);
    for (size_t i = 0; i < 8; ++i) {
        std::vector<float> clip = cyxwiz::test::Tone(1600 + 400 * (i % 4), (i % 2 ? 1500.0 : 420.0) + 25.0 * i, kRate,
                                                     0.05 + 0.02 * static_cast<double>(i));
        for (size_t s = 0; s < clip.size(); ++s) clip[s] = scale * (clip[s] + 0.01f * static_cast<float>(std::sin(0.37 * s * (i + 1))));
        cyxwiz::test::WriteAudio(folder / (i % 2 ? "high" : "low") / ("r" + std::to_string(i) + ".wav"),
                                 SF_FORMAT_WAV | SF_FORMAT_FLOAT, kRate, clip);
    }
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = 0.25f;  // 2000 samples: longer than some recordings
    entry.clip_mode = mode;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

cyxwiz::AudioPreprocessingConfig Mel(cyxwiz::AudioDeltas deltas) {
    cyxwiz::AudioPreprocessingConfig settings;
    settings.has_feature_node = true;
    settings.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    settings.spec.n_fft = 256;
    settings.spec.hop_length = 128;
    settings.spec.n_mels = static_cast<int>(kMels);
    settings.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    settings.deltas = deltas;
    return settings;
}

const cyxwiz::SampleSplitSettings kSplit{0.5f, 0.25f, 0.25f, true, 3};

std::unique_ptr<cyxwiz::AudioDatasetBatcher> Batcher(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& settings,
                                                     const std::string& statistics) {
    auto batcher = std::make_unique<cyxwiz::AudioDatasetBatcher>(entry, settings, 4, kSplit, true, 5);
    cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
    transform.normalize = !statistics.empty();
    transform.statistics = statistics.empty() ? "same" : statistics;
    batcher->SetRoleTransform(transform);
    batcher->PrepareFittedSteps({}, true);
    return batcher;
}

// Row `row` as a picked sample (Local Debug's) reads it: (bins, frames, 1) and its own frames.
std::pair<af::array, int32_t> Picked(cyxwiz::AudioDatasetBatcher& batcher, size_t row) {
    const auto sample = batcher.GetSourceSamples({row});
    if (!sample) throw std::runtime_error("no sample " + std::to_string(row));
    const auto& shape = sample->data.Shape();
    const af::array values(static_cast<dim_t>(shape[2]), static_cast<dim_t>(shape[1]), 1, sample->data.ReadData<float>());
    return {values, sample->lengths.ReadData<int32_t>()[0]};
}

// Every clip of a padded training batch: its deltas blocks are ComputeDeltas
// of its feature block over its own frames, bit for bit. Counts the clips
// shorter than the batch.
bool BatchDeltasAreOwn(const cyxwiz::Batch& batch, size_t& shorter) {
    const auto& shape = batch.data.Shape();
    const auto frames = static_cast<dim_t>(shape[1]), bins = static_cast<dim_t>(shape[2]);
    const af::array all(bins, frames, static_cast<dim_t>(batch.size), batch.data.ReadData<float>());
    const af::array own(static_cast<dim_t>(batch.size), batch.lengths.ReadData<int32_t>());
    const af::array base = Block(all, 0, kMels);
    const af::array d1 = cyxwiz::audio::ComputeDeltas(base, own, 5);
    for (size_t c = 0; c < batch.size; ++c) shorter += batch.lengths.ReadData<int32_t>()[c] < frames ? 1 : 0;
    return bins == 3 * kMels && Host(Block(all, kMels, kMels)) == Host(d1) &&
           Host(Block(all, 2 * kMels, kMels)) == Host(cyxwiz::audio::ComputeDeltas(d1, own, 5));
}

// Through the batcher: Head and whole clips read the features set (prepared
// once), Random the waveform set (features per batch); recordings shorter
// than the cap. With no Normalize, the deltas block of a picked clip, and of
// every clip of a padded batch, is ComputeDeltas of its feature block over
// its own frames.
void TestThroughTheSet(const fs::path& root) {
    std::cout << "through the prepared set: Head, Whole and Random clips\n";
    for (const auto mode : {cyxwiz::AudioClipMode::Head, cyxwiz::AudioClipMode::Whole, cyxwiz::AudioClipMode::Random}) {
        const std::string word = cyxwiz::AudioClipModeWord(mode);
        const Entry entry = WriteSet(root / ("set_" + word), mode);
        auto batcher = Batcher(entry, Mel(cyxwiz::AudioDeltas::DeltaDelta), "");
        Check(batcher->FeatureShape().bins == 3 * kMels, word + ": the batcher's features are three blocks wide");
        bool own_deltas = true, shorter = false;
        for (size_t row = 0; row < entry.manifest->rows.size(); ++row) {
            const auto [values, own] = Picked(*batcher, row);
            shorter = shorter || own < values.dims(1);
            const af::array length = af::constant(own, 1, s32);
            const af::array base = Block(values, 0, kMels);
            const af::array d1 = cyxwiz::audio::ComputeDeltas(base, length, 5);
            own_deltas = own_deltas && Host(Block(values, kMels, kMels)) == Host(d1) &&
                         Host(Block(values, 2 * kMels, kMels)) == Host(cyxwiz::audio::ComputeDeltas(d1, length, 5));
        }
        Check(own_deltas && (mode == cyxwiz::AudioClipMode::Whole || shorter),
              word + ": each clip's deltas over its own frames (a recording shorter than the cap: its own, 0 after), "
                     "bit for bit");
        batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        batcher->Reset();
        bool batches_own = true;
        size_t shorter_in_batches = 0;
        while (!batcher->IsEpochComplete()) {
            const auto batch = batcher->GetNextBatch();
            if (batch.size == 0) break;
            batches_own = BatchDeltasAreOwn(batch, shorter_in_batches) && batches_own;
        }
        Check(batches_own && shorter_in_batches > 0,
              word + ": in padded training batches (" + std::to_string(shorter_in_batches) +
                  " clips shorter than their batch) each clip's deltas are its own, the padding never read");
        // Local Debug's sample: the same batcher, the same width.
        const auto sample = batcher->GetSourceSamples({0});
        Check(sample && sample->data.Shape().at(2) == 3 * kMels, word + ": a picked sample (Local Debug's) has every block");
    }
}

// Per clip: each block by its own mean and std over the clip's own frames.
void TestPerClipBlocks(const fs::path& root) {
    std::cout << "per-clip Normalize, block by block\n";
    const Entry entry = WriteSet(root / "per_clip", cyxwiz::AudioClipMode::Head);
    auto with = Batcher(entry, Mel(cyxwiz::AudioDeltas::DeltaDelta), "per_clip");
    auto without = Batcher(entry, Mel(cyxwiz::AudioDeltas::None), "per_clip");
    bool centred = true, same_base = true;
    double worst_mean = 0.0, worst_std = 0.0;
    for (size_t row = 0; row < entry.manifest->rows.size(); ++row) {
        const auto [values, own] = Picked(*with, row);
        const auto [plain, plain_own] = Picked(*without, row);
        same_base = same_base && own == plain_own && Host(Block(values, 0, kMels)) == Host(plain);
        for (dim_t block = 0; block < 3; ++block) {
            const std::vector<float> v = Host(Block(values, block * kMels, kMels)(af::span, af::seq(0, own - 1)));
            double sum = 0.0, squares = 0.0;
            for (const float x : v) sum += x;
            const double mean = sum / static_cast<double>(v.size());
            for (const float x : v) squares += (x - mean) * (x - mean);
            const double std = std::sqrt(squares / static_cast<double>(v.size()));
            worst_mean = std::max(worst_mean, std::fabs(mean));
            worst_std = std::max(worst_std, std::fabs(std - 1.0));
        }
        centred = centred && worst_mean < 1e-4 && worst_std < 1e-3;
    }
    std::printf("    largest |mean| %.2e, largest |std - 1| %.2e\n", worst_mean, worst_std);
    Check(centred, "every block of every clip has mean 0 and std 1 over its own frames");
    Check(same_base, "the feature's block is the per-clip Normalize without deltas, bit for bit");

    auto per_bin = Batcher(entry, Mel(cyxwiz::AudioDeltas::DeltaDelta), "per_bin");
    Check(per_bin->BinStatistics() && per_bin->BinStatistics()->mean.size() == 3 * kMels,
          "Per bin fits one mean and std for each of the three blocks' bins");
}

// A gain of g dB on dB features moves the feature's block by g (top_db floor
// included) and leaves the deltas as they were; a per-clip Normalize removes it.
void TestGain(const fs::path& root) {
    std::cout << "a gain on dB features\n";
    constexpr float kGain = 6.0f;
    const Entry quiet = WriteSet(root / "gain_0", cyxwiz::AudioClipMode::Head);
    const Entry loud = WriteSet(root / "gain_6", cyxwiz::AudioClipMode::Head, kGain);
    for (const std::string statistics : {"", "per_clip"}) {
        auto a = Batcher(quiet, Mel(cyxwiz::AudioDeltas::DeltaDelta), statistics);
        auto b = Batcher(loud, Mel(cyxwiz::AudioDeltas::DeltaDelta), statistics);
        double base_shift = 0.0, delta_shift = 0.0, largest = 0.0;
        for (size_t row = 0; row < quiet.manifest->rows.size(); ++row) {
            const auto [x, own] = Picked(*a, row);
            const auto [y, own_b] = Picked(*b, row);
            const std::vector<float> xb = Host(Block(x, 0, kMels)), yb = Host(Block(y, 0, kMels));
            const std::vector<float> xd = Host(Block(x, kMels, 2 * kMels)), yd = Host(Block(y, kMels, 2 * kMels));
            const double expected = statistics.empty() ? kGain : 0.0;
            for (size_t i = 0; i < xb.size(); ++i)
                if (i / kMels < static_cast<size_t>(own)) base_shift = std::max(base_shift, std::fabs(yb[i] - xb[i] - expected));
            for (size_t i = 0; i < xd.size(); ++i) {
                delta_shift = std::max(delta_shift, std::fabs(static_cast<double>(yd[i]) - xd[i]));
                largest = std::max(largest, std::fabs(static_cast<double>(xd[i])));
            }
        }
        const std::string name = statistics.empty() ? "no Normalize" : "per clip";
        std::printf("    %-12s feature block off by %.2e, deltas moved by %.2e (largest %.2f)\n", name.c_str(), base_shift,
                    delta_shift, largest);
        // Bands near the top_db floor hold a power of 1e-8 of the peak's, where
        // float32 gives the dB to about 1e-3 (8.8e-4 on the CPU, 1.2e-3 on
        // OpenCL); 5e-3 is still a thousandth of the gain.
        Check(base_shift < 5e-3 && delta_shift < 1e-4 * std::max(1.0, largest),
              name + (statistics.empty() ? ": +6 dB moves every value of the feature's block by 6 and no delta"
                                         : ": a per-clip Normalize removes the gain from every block"));
    }
}

// Frequency masks: drawn over one block's bins, the same band in every block.
void TestMasks(const fs::path& root) {
    std::cout << "the masks and the blocks\n";
    constexpr int64_t kBase = 40, kMaskFrames = 30;
    const std::vector<int32_t> own_frames{30, 12, 1};
    const std::vector<int64_t> rows{3, 11, 27};
    constexpr uint64_t kRound = (uint64_t{9} << 32) | 4;
    for (const int widest : {10, 100}) {  // 100: wider than the feature's 40 bins
        cyxwiz::AudioAugmentationSpec spec;
        spec.gain_probability = spec.noise_probability = 0.0f;
        spec.freq_mask_probability = 1.0f;
        spec.time_mask_probability = 0.0f;
        spec.freq_masks = 3;
        spec.freq_mask_bins = widest;
        const af::array ones = af::constant(1.0f, 3 * kBase, kMaskFrames, 3);
        const std::vector<float> masked = Host(cyxwiz::MaskAudioFeatures(ones, own_frames, rows, kRound, spec, 3, 0, "test"));
        const std::vector<float> one_block =
            Host(cyxwiz::MaskAudioFeatures(af::constant(1.0f, kBase, kMaskFrames, 3), own_frames, rows, kRound, spec, 1, 0, "test"));
        bool copies = true, inside = true, same_as_plain = true;
        size_t bands = 0;
        for (size_t c = 0; c < 3; ++c) {
            const cyxwiz::AudioMaskDraws draws = cyxwiz::DrawAudioMasks(spec, kRound, rows[c], kBase, own_frames[c]);
            bands += draws.bins.size();
            for (const auto& [first, end] : draws.bins)
                inside = inside && first >= 0 && end <= kBase && end - first <= std::min<int64_t>(widest, kBase);
            for (int64_t f = 0; f < kMaskFrames; ++f)
                for (int64_t bin = 0; bin < 3 * kBase; ++bin) {
                    bool in_band = false;
                    for (const auto& [first, end] : draws.bins) in_band = in_band || (bin % kBase >= first && bin % kBase < end);
                    const float v = masked[static_cast<size_t>((static_cast<int64_t>(c) * kMaskFrames + f) * 3 * kBase + bin)];
                    copies = copies && v == (in_band ? 0.0f : 1.0f);
                    if (bin < kBase)
                        same_as_plain = same_as_plain &&
                                        v == one_block[static_cast<size_t>((static_cast<int64_t>(c) * kMaskFrames + f) * kBase + bin)];
                }
        }
        const std::string name = "bands up to " + std::to_string(widest) + " bins";
        Check(bands > 0 && copies, name + ": exactly the drawn bands are 0, at the same bins of every block");
        Check(inside, name + ": every band lies inside the feature's own bins (none crosses into the deltas), at most "
                             "min(setting, the feature's bins) wide");
        Check(same_as_plain, name + ": the feature's block is masked as without deltas (the same draws)");
    }
    {
        cyxwiz::AudioAugmentationSpec spec;
        spec.gain_probability = spec.noise_probability = spec.freq_mask_probability = 0.0f;
        spec.time_mask_probability = 1.0f;
        spec.time_masks = 2;
        spec.time_mask_frames = 8;
        const std::vector<float> masked =
            Host(cyxwiz::MaskAudioFeatures(af::constant(1.0f, 3 * kBase, kMaskFrames, 3), own_frames, rows, kRound, spec, 3, 0, "test"));
        bool whole_frames = true;
        for (size_t c = 0; c < 3; ++c)
            for (int64_t f = 0; f < kMaskFrames; ++f) {
                const size_t at = static_cast<size_t>((static_cast<int64_t>(c) * kMaskFrames + f) * 3 * kBase);
                for (int64_t bin = 1; bin < 3 * kBase; ++bin) whole_frames = whole_frames && masked[at + bin] == masked[at];
            }
        Check(whole_frames, "a time mask covers every bin of its frames, the deltas included");
    }
    bool refused = false;
    try {
        cyxwiz::AudioAugmentationSpec spec;
        (void)cyxwiz::MaskAudioFeatures(af::constant(1.0f, 40, 5, 1), {5}, {0}, 1, spec, 3, 0, "test");
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "bins that are not whole blocks are refused");

    // Through the batcher, after a per-clip Normalize: a bin of the feature
    // that is 0 in every frame is 0 in every block.
    const Entry entry = WriteSet(root / "masks", cyxwiz::AudioClipMode::Head);
    cyxwiz::AudioPreprocessingConfig settings = Mel(cyxwiz::AudioDeltas::DeltaDelta);
    settings.has_augmentation = true;
    settings.augmentation.gain_probability = settings.augmentation.noise_probability = 0.0f;
    settings.augmentation.time_mask_probability = 0.0f;
    settings.augmentation.freq_mask_probability = 1.0f;
    settings.augmentation.freq_masks = 2;
    settings.augmentation.freq_mask_bins = 4;
    auto batcher = Batcher(entry, settings, "per_clip");
    batcher->SetPhase(cyxwiz::BatcherPhase::Train);
    batcher->Reset();
    const auto batch = batcher->GetNextBatch();
    const auto& shape = batch.data.Shape();
    const float* v = batch.data.ReadData<float>();
    const auto frames = static_cast<size_t>(shape[1]), bins = static_cast<size_t>(shape[2]);
    bool together = bins == 3 * kMels;
    size_t silent = 0;
    for (size_t c = 0; together && c < batch.size; ++c) {
        const size_t own = static_cast<size_t>(batch.lengths.ReadData<int32_t>()[c]);
        for (size_t bin = 0; bin < kMels; ++bin) {
            bool zero[3] = {true, true, true};
            for (size_t block = 0; block < 3; ++block)
                for (size_t t = 0; t < own; ++t) zero[block] = zero[block] && v[(c * frames + t) * bins + block * kMels + bin] == 0.0f;
            together = together && zero[0] == zero[1] && zero[1] == zero[2];
            silent += zero[0] ? 1 : 0;
        }
    }
    Check(together && silent > 0, "a training batch: each masked band is 0 in the feature, the deltas and the delta-deltas (" +
                                      std::to_string(silent) + " bands)");
}

void TestPresentation() {
    std::cout << "what Properties and the Data Input say\n";
    const auto config = CompiledWith({{"n_mfcc", "13"}, {"deltas", "delta_delta"}});
    gui::MLNode node;
    for (const auto& n : AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}, {{"n_mfcc", "13"}, {"deltas", "delta_delta"}},
                                    T::MFCC).nodes)
        if (n.type == T::MFCC) node = n;
    std::string computes, gives, matches;
    for (const auto& row : cyxwiz::audio_input_view::WhatItDoes(node, &config)) {
        if (row.label == "Computes") computes = row.value;
        if (row.label == "Gives") gives = row.value;
        if (row.label == "Matches") matches = row.value;
    }
    Check(Has(gives, "[frames x 39] per clip: 39 values (13 coefficients, their deltas and delta-deltas)"), "Gives: " + gives);
    Check(Has(computes, "each value's deltas over 5 frames and the deltas of those") && Has(computes, "own frames"),
          "Computes: " + computes);
    Check(Has(matches, "compute_deltas"), "Matches: " + matches);
}

void TestTrains(const Entry& entry, const fs::path& root) {
    std::cout << "a graph with deltas trains\n";
    auto config = Compile(AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}},
                                           {{"n_mfcc", "8"}, {"n_mels", std::to_string(kMels)}, {"deltas", "delta_delta"}}, T::MFCC,
                                           "per_bin"));
    if (!config.is_valid) {
        Check(false, "compiles: " + ErrorsOf(config));
        return;
    }
    config.epochs = 2;
    const auto trained = Train(entry, config, root / "train");
    Check(trained.error.empty() && trained.metrics.is_complete && std::isfinite(trained.metrics.train_loss),
          "MFCC + deltas + delta-deltas -> Normalize per bin -> Dense: a finite loss (" + trained.error + ")");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_deltas")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_deltas_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry entry = WriteClips(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, entry);
        TestCompile();
        TestBlocks();
        TestPresentation();
        TestThroughTheSet(root);
        TestPerClipBlocks(root);
        TestGain(root);
        TestMasks(root);
        TestTrains(entry, root);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(kDataset);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
