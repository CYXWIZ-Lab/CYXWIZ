// The Kaldi Filterbank and Chroma nodes, and what a Spectrogram, Mel
// Spectrogram or MFCC node can add to its features: pre-emphasis, PCEN as the
// scale, extra values per frame (TOFIX251 251.21a).
// Checked here: every setting read and refused by its name; the compiled shape
// is what the batches hold; the values are the cyxwiz::audio functions' of
// each clip alone, whatever batch it is in; a graph saved without the settings
// keeps the key of its prepared set and every new setting changes it; Normalize
// scales each extra value by its own numbers and frequency masks leave them;
// a checkpoint's record gives every setting back and names what changed; Speak
// and Mel to Audio refuse a Mel they cannot make sound from; Properties shows
// a setting only where it is read and says how many values the model reads;
// graphs with them train.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_augmentation.h"
#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/properties_presentation.h"
#include "../src/core/sha256_digest.h"
#include "../src/gui/loaders/data_loader.h"
#include "../src/gui/properties_parameter_rules.h"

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
namespace audio = cyxwiz::audio;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "audio_feature_options";
const Params kAllExtra{{"rms", "true"}, {"zero_crossings", "true"}, {"spectral_centroid", "true"},
                       {"spectral_bandwidth", "true"}, {"spectral_rolloff", "true"}};

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

double Farthest(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double farthest = 0.0;
    for (size_t i = 0; i < a.size(); ++i) farthest = std::max(farthest, std::fabs(static_cast<double>(a[i]) - b[i]));
    return std::isfinite(farthest) ? farthest : INFINITY;
}

Params With(Params a, const Params& b) {
    for (const auto& [key, value] : b) a[key] = value;
    return a;
}

Graph GraphOf(const Params& feature, T type, const std::string& statistics = "per_bin") {
    return AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}, feature, type, statistics);
}

cyxwiz::TrainingConfiguration CompiledWith(const Params& feature, T type, const std::string& statistics = "per_bin") {
    return Compile(GraphOf(feature, type, statistics));
}

cyxwiz::AudioPreprocessingConfig Read(const Params& feature, T type) {
    cyxwiz::AudioPreprocessingConfig config;
    const Graph g = GraphOf(feature, type);
    for (const auto& node : g.nodes)
        if (node.type == type)
            if (const std::string wrong = cyxwiz::ReadAudioFeatureNode(node, config); !wrong.empty())
                throw std::runtime_error(wrong);
    return config;
}

void TestCompile() {
    std::cout << "the compiled shape and the refusals\n";
    const auto shape = [](const Params& feature, T type) {
        const auto config = CompiledWith(feature, type);
        return config.is_valid ? config.input_shape : std::vector<size_t>{};
    };
    const auto is = [&](const Params& feature, T type, size_t frames, size_t values, const std::string& what) {
        const auto got = shape(feature, type);
        Check(got == std::vector<size_t>({frames, values}),
              what + ": " + (got.size() == 2 ? std::to_string(got[0]) + " x " + std::to_string(got[1])
                                             : ErrorsOf(CompiledWith(feature, type))));
    };
    // 2000 samples of 8 kHz: 25 ms = 200, 10 ms = 80.
    is({{"n_mels", "23"}}, T::KaldiFilterbank, 1 + (2000 - 200) / 80, 23, "Kaldi Filterbank, whole frames only");
    is({{"n_mels", "40"}, {"snip_edges", "false"}}, T::KaldiFilterbank, (2000 + 40) / 80, 40, "a frame for every shift");
    is({}, T::Chroma, kFrames, 12, "Chroma, 12 classes on n_fft 256, hop 128");
    is({{"n_chroma", "24"}, {"center", "false"}}, T::Chroma, 1 + (2000 - 256) / 128, 24, "Chroma, 24 classes, not centred");
    is({{"rms", "true"}, {"spectral_centroid", "true"}}, T::MelSpectrogram, kFrames, kMels + 2, "a Mel with two extra values");
    is(With(kAllExtra, {{"n_mfcc", "5"}, {"deltas", "delta_delta"}}), T::MFCC, kFrames, 3 * 5 + 5,
       "5 MFCCs, deltas, delta-deltas and five extra values, which have no deltas");
    is({{"scale", "pcen"}, {"preemphasis", "0.97"}}, T::Spectrogram, kFrames, 129, "PCEN and pre-emphasis keep the shape");
    is({{"rolloff_share", "0.5"}}, T::MelSpectrogram, kFrames, kMels, "the rolloff's share without the rolloff adds nothing");

    const auto refused = [&](const Params& feature, T type, const std::string& part) {
        const auto config = CompiledWith(feature, type);
        Check(!config.is_valid && Has(ErrorsOf(config), part), "refused by name: " + ErrorsOf(config));
    };
    refused({{"scale", "pcen"}, {"n_mfcc", "5"}}, T::MFCC, "scale must be db or log for MFCC");
    refused({{"preemphasis", "1.5"}}, T::MelSpectrogram, "preemphasis must be from 0 (off) to 1, not '1.5'");
    refused({{"rolloff_share", "1"}}, T::MelSpectrogram, "rolloff_share must be above 0 and below 1, not '1'");
    refused({{"rms", "loud"}}, T::MelSpectrogram, "rms must be");
    refused({{"scale", "pcen"}, {"pcen_time_constant", "0"}}, T::MelSpectrogram, "PCEN's time constant must be above 0");
    refused({{"scale", "pcen"}, {"pcen_power", "0"}}, T::Spectrogram, "power");
    refused({{"window", "blackman"}}, T::KaldiFilterbank, "window must be povey, hann, hamming or rectangular");
    refused({{"n_mels", "3"}}, T::KaldiFilterbank, "n_mels must be");
    refused({{"sample_scale", "loud"}}, T::KaldiFilterbank, "sample_scale must be");
    refused({{"frame_length_ms", "300"}}, T::KaldiFilterbank, "a clip is 2000 samples long at 8000 Hz, and a frame here needs 2400");
    refused({{"n_chroma", "2000"}}, T::Chroma, "n_chroma must be at most 1024");
    refused({{"n_chroma", "0"}}, T::Chroma, "n_chroma must be");
    Check(CompiledWith({{"pcen_power", "0"}}, T::MelSpectrogram).is_valid,
          "PCEN's numbers are read with PCEN only: a hidden setting refuses nothing");

    // Frequencies in Hz need a Normalize; loudness does not.
    const auto warned = [](const cyxwiz::TrainingConfiguration& config) {
        return std::any_of(config.issues.begin(), config.issues.end(), [](const auto& issue) {
            return issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "frequencies in Hz");
        });
    };
    Check(warned(CompiledWith({{"spectral_centroid", "true"}}, T::MelSpectrogram, "")) &&
              !warned(CompiledWith({{"spectral_centroid", "true"}}, T::MelSpectrogram)) &&
              !warned(CompiledWith({{"rms", "true"}}, T::MelSpectrogram, "")),
          "a spectral centroid without a Normalize is warned about");
}

// Two clips in one batch, the second with zeros after its own samples.
struct PaddedBatch {
    std::vector<float> waves = std::vector<float>(4000, 0.0f);
    std::vector<int32_t> lengths{2000, 1203};
    std::vector<float> Clip(size_t c) const {
        return {waves.begin() + 2000 * c, waves.begin() + 2000 * c + lengths[c]};
    }
};

PaddedBatch MakeBatch() {
    PaddedBatch b;
    for (size_t c = 0; c < 2; ++c) {
        const std::vector<float> tone = cyxwiz::test::Tone(static_cast<size_t>(b.lengths[c]), c ? 1700.0 : 440.0, kRate, 0.4);
        for (size_t i = 0; i < tone.size(); ++i)
            b.waves[2000 * c + i] = tone[i] + 0.05f * static_cast<float>(std::sin(0.013 * static_cast<double>(i * i))) + 0.02f;
    }
    return b;
}

// What the node's settings mean, said with the library's own functions on one
// clip alone (bins, frames).
af::array Expected(const std::vector<float>& clip, const cyxwiz::AudioPreprocessingConfig& config) {
    const cyxwiz::AudioFeatureOptions& o = config.options;
    af::array wave(static_cast<dim_t>(clip.size()), clip.data());
    if (config.feature_type == cyxwiz::AudioFeatureType::KaldiFilterbank) {
        audio::KaldiFbankSpec kaldi = o.kaldi;
        kaldi.sample_rate = kRate;
        return audio::KaldiFbank(o.kaldi_sixteen_bit ? wave * 32768.0f : wave, kaldi);
    }
    const audio::AudioFeatureSpec spec = cyxwiz::AudioFeatureSpecOf(config, kRate);
    audio::AudioFeatureSpec unscaled = spec;  // the spectrogram functions end with their spec's own scale
    unscaled.scale = audio::FeatureScale::Linear;
    if (o.preemphasis != 0.0f) wave = audio::Preemphasis(wave, o.preemphasis);
    if (config.feature_type == cyxwiz::AudioFeatureType::Chroma)
        return audio::ChromaSpectrogram(audio::Spectrogram(wave, unscaled), spec, o.chroma_classes, o.chroma_tuning);
    af::array out;
    if (config.feature_type == cyxwiz::AudioFeatureType::MFCC) out = audio::Mfcc(wave, spec);
    else {
        const af::array linear = config.feature_type == cyxwiz::AudioFeatureType::Spectrogram
                                     ? audio::Spectrogram(wave, unscaled)
                                     : audio::MelSpectrogram(wave, unscaled);
        out = o.pcen ? audio::Pcen(linear, spec, *o.pcen) : audio::ScaleFeatures(linear, spec);
    }
    if (config.deltas != cyxwiz::AudioDeltas::None) {
        const af::array frames = af::constant(static_cast<int>(out.dims(1)), 1, s32);
        const af::array d1 = audio::ComputeDeltas(out, frames, config.delta_win_length);
        const af::array both = config.deltas == cyxwiz::AudioDeltas::DeltaDelta
                                   ? af::join(0, d1, audio::ComputeDeltas(d1, frames, config.delta_win_length))
                                   : d1;
        out = af::join(0, out, both);
    }
    // librosa's: on the magnitude spectrum, whatever the feature's Power is.
    audio::AudioFeatureSpec magnitude = unscaled;
    magnitude.power = 1.0f;
    const af::array spectrum = audio::Spectrogram(wave, magnitude);
    const cyxwiz::AudioFrameValues& extra = o.frame_values;
    const auto add = [&out](const af::array& row) { out = af::join(0, out, af::moddims(row, 1, out.dims(1))); };
    if (extra.rms) add(audio::RmsEnergy(wave, spec));
    if (extra.zero_crossings) add(audio::ZeroCrossingRate(wave, spec));
    if (extra.centroid) add(audio::SpectralCentroid(spectrum, spec));
    if (extra.bandwidth) add(audio::SpectralBandwidth(spectrum, spec));
    if (extra.rolloff) add(audio::SpectralRolloff(spectrum, spec, extra.rolloff_share));
    return out;
}

void TestValues() {
    std::cout << "the values: the library's functions, clip by clip, whatever the batch\n";
    const PaddedBatch b = MakeBatch();
    const std::vector<std::pair<std::string, std::pair<T, Params>>> cases = {
        {"Kaldi Filterbank", {T::KaldiFilterbank, {{"n_mels", "23"}}}},
        {"Kaldi, every setting changed",
         {T::KaldiFilterbank,
          {{"n_mels", "10"}, {"frame_length_ms", "20"}, {"frame_shift_ms", "7.5"}, {"window", "hamming"}, {"preemphasis", "0"},
           {"remove_dc_offset", "false"}, {"snip_edges", "false"}, {"round_to_power_of_two", "false"}, {"fmin", "100"},
           {"fmax", "-500"}, {"spectrum", "magnitude"}, {"log", "false"}}}},
        {"Kaldi, 16-bit samples", {T::KaldiFilterbank, {{"n_mels", "23"}, {"sample_scale", "sixteen_bit"}}}},
        {"Chroma", {T::Chroma, {}}},
        {"Chroma, 24 classes tuned by 0.3", {T::Chroma, {{"n_chroma", "24"}, {"tuning", "0.3"}, {"window", "hamming"}}}},
        {"a Mel with PCEN", {T::MelSpectrogram, {{"scale", "pcen"}}}},
        {"a Spectrogram with PCEN of other numbers",
         {T::Spectrogram, {{"scale", "pcen"}, {"pcen_gain", "0.6"}, {"pcen_bias", "1"}, {"pcen_power", "0.3"},
                           {"pcen_time_constant", "0.1"}, {"pcen_epsilon", "1e-4"}}}},
        {"a Mel of the pre-emphasised clip", {T::MelSpectrogram, {{"preemphasis", "0.97"}}}},
        {"an MFCC of the pre-emphasised clip", {T::MFCC, {{"n_mfcc", "5"}, {"preemphasis", "0.9"}}}},
        {"a Mel, its deltas and every extra value", {T::MelSpectrogram, With(kAllExtra, {{"deltas", "delta"}})}},
        {"a Spectrogram of Power 1 and a rolloff at half",
         {T::Spectrogram, {{"power", "1"}, {"scale", "linear"}, {"spectral_centroid", "true"}, {"spectral_rolloff", "true"},
                           {"rolloff_share", "0.5"}}}},
        {"an MFCC with every extra value, pre-emphasised",
         {T::MFCC, With(kAllExtra, {{"n_mfcc", "5"}, {"preemphasis", "0.5"}, {"center", "false"}})}},
    };
    for (const auto& [what, node] : cases) {
        const auto config = Read(node.second, node.first);
        std::vector<int32_t> frames;
        const af::array together =
            cyxwiz::ComputeAudioFeatures(cyxwiz::Tensor({2, 2000}, b.waves.data()), b.lengths, kRate, config, frames);
        double farthest = 0.0, largest = 0.0;
        bool zeros = true, counted = together.dims(0) == static_cast<dim_t>(cyxwiz::AudioFeatureBins(config));
        for (size_t c = 0; c < 2; ++c) {
            const std::vector<float> clip = b.Clip(c);
            const af::array expected = Expected(clip, config);
            counted = counted && frames.at(c) == expected.dims(1) &&
                      frames[c] == cyxwiz::AudioFeatureFrames(config, kRate, b.lengths[c]);
            const af::array own = together(af::span, af::seq(0, frames[c] - 1), static_cast<int>(c));
            // Each row against the size of its own values: Hz beside dB.
            for (dim_t row = 0; row < together.dims(0) && counted; ++row) {
                const auto r = static_cast<int>(row);
                const std::vector<float> wanted = Host(expected(r, af::span));
                double size = 1.0;
                for (const float v : wanted) size = std::max(size, std::fabs(static_cast<double>(v)));
                farthest = std::max(farthest, Farthest(Host(own(r, af::span)), wanted) / size);
                largest = std::max(largest, size);
            }
            if (frames[c] < together.dims(1)) {
                const std::vector<float> after = Host(together(af::span, af::seq(frames[c], af::end), static_cast<int>(c)));
                zeros = zeros && std::all_of(after.begin(), after.end(), [](float v) { return v == 0.0f; });
            }
        }
        char text[64];
        std::snprintf(text, sizeof(text), " (farthest %.1e of a row's largest)", farthest);
        Check(counted && zeros && farthest < 2e-4 && std::isfinite(largest),
              what + ": each clip's own frames as alone, 0 after them" + text);
    }
}

// A set's key with the settings text an Engine before these settings wrote.
void TestKeys(const Entry& entry) {
    std::cout << "the prepared set's key\n";
    const auto key = [&](const cyxwiz::AudioPreprocessingConfig& features) {
        cyxwiz::PreparedAudioSpec spec;
        spec.kind = cyxwiz::PreparedAudioKind::Features;
        spec.sample_rate = kRate;
        spec.clip_mode = cyxwiz::AudioClipMode::Head;
        spec.clip_samples = 2000;
        spec.features = features;
        return cyxwiz::PreparedAudioSetKey(entry, spec, "arrayfire_cpu:test");
    };
    const std::string before =
        "cyxwiz_prepared_audio_v1\nkind=features\nrecordings=" + entry.manifest->fingerprint +
        "\nrate=8000\ndsp=1\ndevice=arrayfire_cpu:test\nclip=head\ncap=2000\n"
        "feature=MelSpectrogram n_fft=256 win_length=256 hop=128 window=hann center=1 pad=reflect power=2 n_mels=12 f_min=0 "
        "f_max=0 mel_scale=htk mel_norm=none scale=db floor=1.00000001e-10 top_db=80 n_mfcc=40";
    cyxwiz::Sha256Hasher hasher;
    std::string digest, error;
    (void)(hasher.Update(before, error) && hasher.Finish(digest, error));
    Check(error.empty() && key(Read({}, T::MelSpectrogram)) == digest,
          "a Mel Spectrogram without the new settings keeps the key it had (its set is not made again)");

    std::set<std::string> keys{digest};
    size_t made = 1;
    const auto another = [&](T type, const Params& changed) {
        keys.insert(key(Read(changed, type)));
        ++made;
    };
    for (const auto& [name, value] : Params{{"preemphasis", "0.97"}, {"scale", "pcen"}, {"rms", "true"}, {"zero_crossings", "true"},
                                            {"spectral_centroid", "true"}, {"spectral_bandwidth", "true"},
                                            {"spectral_rolloff", "true"}})
        another(T::MelSpectrogram, {{name, value}});
    for (const char* number : {"pcen_gain", "pcen_bias", "pcen_power", "pcen_time_constant", "pcen_epsilon"})
        another(T::MelSpectrogram, {{"scale", "pcen"}, {number, "0.25"}});
    another(T::MelSpectrogram, {{"spectral_rolloff", "true"}, {"rolloff_share", "0.5"}});
    another(T::KaldiFilterbank, {});
    for (const auto& [name, value] :
         Params{{"frame_length_ms", "20"}, {"frame_shift_ms", "5"}, {"window", "hann"}, {"preemphasis", "0"},
                {"remove_dc_offset", "false"}, {"snip_edges", "false"}, {"round_to_power_of_two", "false"}, {"n_mels", "40"},
                {"fmin", "50"}, {"fmax", "3000"}, {"spectrum", "magnitude"}, {"log", "false"}, {"sample_scale", "sixteen_bit"}})
        another(T::KaldiFilterbank, {{name, value}});
    another(T::Chroma, {});
    for (const auto& [name, value] : Params{{"n_fft", "512"}, {"win_length", "128"}, {"hop_length", "64"}, {"window", "hamming"},
                                            {"center", "false"}, {"n_chroma", "24"}, {"tuning", "0.5"}})
        another(T::Chroma, {{name, value}});
    Check(keys.size() == made, "each new setting alone is another set (" + std::to_string(keys.size()) + " keys of " +
                                   std::to_string(made) + ")");
    Check(key(Read({{"rolloff_share", "0.5"}, {"pcen_gain", "0.5"}}, T::MelSpectrogram)) == digest,
          "a setting nothing reads (the share without the rolloff, PCEN's numbers without PCEN) changes no key");
}

const cyxwiz::SampleSplitSettings kAllTrain{1.0f, 0.0f, 0.0f, false, 5};

std::unique_ptr<cyxwiz::AudioDatasetBatcher> Batcher(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features,
                                                     const std::string& statistics) {
    auto batcher = std::make_unique<cyxwiz::AudioDatasetBatcher>(entry, features, 5, kAllTrain, false, 5);
    cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
    transform.normalize = !statistics.empty();
    transform.statistics = statistics;
    batcher->SetRoleTransform(transform);
    if (statistics == "per_bin") batcher->PrepareFittedSteps({}, true);
    return batcher;
}

// A Mel with deltas and two extra values through the batcher.
void TestThroughTheSet(const Entry& entry) {
    std::cout << "Normalize and the masks beside the extra values\n";
    const Params settings{{"deltas", "delta"}, {"rms", "true"}, {"spectral_centroid", "true"}};
    const cyxwiz::AudioPreprocessingConfig features = Read(settings, T::MelSpectrogram);
    const size_t width = 2 * kMels + 2;
    auto plain = Batcher(entry, features, "");
    auto per_clip = Batcher(entry, features, "per_clip");
    auto per_bin = Batcher(entry, features, "per_bin");
    Check(plain->FeatureShape().bins == width && per_bin->BinStatistics() && per_bin->BinStatistics()->mean.size() == width,
          "the batcher's frames hold both blocks and the two values; Per bin fits each of the " + std::to_string(width));
    double worst_mean = 0.0, worst_std = 0.0;
    size_t judged[2] = {0, 0};
    bool raw_hz = false;
    for (size_t row = 0; row < entry.manifest->rows.size(); ++row) {
        const auto unscaled = plain->GetSourceSamples({row});
        const auto scaled = per_clip->GetSourceSamples({row});
        if (!unscaled || !scaled) { Check(false, "clip " + std::to_string(row) + " cannot be read"); return; }
        const size_t own = static_cast<size_t>(scaled->lengths.ReadData<int32_t>()[0]);
        const float* raw = unscaled->data.ReadData<float>();
        const float* v = scaled->data.ReadData<float>();  // [1, frames, width]
        for (const size_t column : {width - 2, width - 1}) {
            // A steady tone's loudness is only centred (the reader's rule for a std under 1e-4).
            double raw_sum = 0.0, raw_squares = 0.0;
            for (size_t f = 0; f < own; ++f) raw_sum += raw[f * width + column];
            for (size_t f = 0; f < own; ++f) raw_squares += std::pow(raw[f * width + column] - raw_sum / own, 2);
            double sum = 0.0, squares = 0.0;
            for (size_t f = 0; f < own; ++f) sum += v[f * width + column];
            for (size_t f = 0; f < own; ++f) squares += std::pow(v[f * width + column] - sum / own, 2);
            worst_mean = std::max(worst_mean, std::fabs(sum / own));
            if (std::sqrt(raw_squares / own) < 1e-3) continue;
            ++judged[column - (width - 2)];
            worst_std = std::max(worst_std, std::fabs(std::sqrt(squares / own) - 1.0));
        }
        raw_hz = raw_hz || raw[width - 1] > 100.0f;
    }
    char text[128];
    std::snprintf(text, sizeof(text), "largest |mean| %.1e, largest |std - 1| %.1e of %zu and %zu clips", worst_mean, worst_std,
                  judged[0], judged[1]);
    Check(raw_hz && judged[0] > 0 && judged[1] > 0 && worst_mean < 1e-3 && worst_std < 1e-2,
          std::string("Per clip scales each extra value by its own mean and std: ") + text);

    // Masks: a frequency mask over every bin of both blocks, never the extras.
    cyxwiz::AudioAugmentationSpec spec;
    spec.freq_mask_probability = 1.0f;
    spec.freq_masks = 4;
    spec.freq_mask_bins = static_cast<int>(kMels) / 2;
    spec.time_mask_probability = 0.0f;
    const std::vector<int32_t> frames{16, 9, 16, 16};
    const std::vector<int64_t> rows{3, 4, 5, 6};
    const af::array ones = af::constant(1.0f, static_cast<dim_t>(width), 16, 4);
    const std::vector<float> masked = Host(cyxwiz::MaskAudioFeatures(ones, frames, rows, 2, spec, 2, 2, "test"));
    const std::vector<float> alone =
        Host(cyxwiz::MaskAudioFeatures(af::constant(1.0f, static_cast<dim_t>(kMels), 16, 4), frames, rows, 2, spec, 1, 0, "test"));
    bool kept = true, same = true;
    size_t zero = 0;
    for (size_t i = 0; i < masked.size(); ++i) {
        const size_t bin = i % width, frame = i / width;
        if (bin >= 2 * kMels) kept = kept && masked[i] == 1.0f;
        else same = same && masked[i] == alone[frame * kMels + bin % kMels];
        zero += masked[i] == 0.0f ? 1 : 0;
    }
    Check(kept && same && zero > 0, "a frequency mask sets the bins of both blocks as without the extra values, and leaves those");
    spec.freq_mask_probability = 0.0f;
    spec.time_mask_probability = 1.0f;
    spec.time_mask_frames = 8;
    const std::vector<float> timed = Host(cyxwiz::MaskAudioFeatures(ones, frames, rows, 2, spec, 2, 2, "test"));
    bool whole_frames = true;
    size_t dark = 0;
    for (size_t f = 0; f < timed.size() / width; ++f) {
        const auto first = timed.begin() + static_cast<std::ptrdiff_t>(f * width);
        whole_frames = whole_frames && std::all_of(first, first + static_cast<std::ptrdiff_t>(width), [&](float v) { return v == *first; });
        dark += *first == 0.0f ? 1 : 0;
    }
    Check(whole_frames && dark > 0, "a time mask sets whole frames, the extra values with them");
}

void TestRecord() {
    std::cout << "a checkpoint's record\n";
    const auto record = [](const Params& feature, T type) {
        return *cyxwiz::RunAudioPreparation(CompiledWith(feature, type));
    };
    const auto change = [&](const Params& trained, const Params& now, T type) {
        return cyxwiz::AudioPreparationChange(record(trained, type), record(now, type));
    };
    struct Case {
        T type;
        Params trained, now;
        std::string named;
    };
    const Params pcen{{"scale", "pcen"}};
    const std::vector<Case> cases = {
        {T::MelSpectrogram, {}, {{"preemphasis", "0.97"}}, "pre-emphasis is now 0.97; the model trained with 0"},
        {T::MelSpectrogram, {}, pcen, "scale is now pcen; the model trained with db"},
        {T::MelSpectrogram, pcen, With(pcen, {{"pcen_gain", "0.5"}}), "PCEN gain is now 0.5"},
        {T::MelSpectrogram, pcen, With(pcen, {{"pcen_bias", "1"}}), "PCEN bias is now 1"},
        {T::MelSpectrogram, pcen, With(pcen, {{"pcen_power", "0.25"}}), "PCEN power is now 0.25"},
        {T::MelSpectrogram, pcen, With(pcen, {{"pcen_time_constant", "1"}}), "PCEN time constant is now 1 s"},
        {T::MelSpectrogram, pcen, With(pcen, {{"pcen_epsilon", "0.001"}}), "PCEN epsilon is now 0.001"},
        {T::MFCC, {}, {{"rms", "true"}, {"spectral_rolloff", "true"}},
         "extra values per frame is now loudness (RMS), spectral rolloff; the model trained with none"},
        {T::MelSpectrogram, {{"spectral_rolloff", "true"}}, {{"spectral_rolloff", "true"}, {"rolloff_share", "0.5"}},
         "rolloff share is now 0.5"},
        {T::KaldiFilterbank, {}, {{"frame_shift_ms", "12.5"}}, "frame shift is now 12.5 ms; the model trained with 10 ms"},
        {T::KaldiFilterbank, {}, {{"window", "hann"}}, "window is now hann; the model trained with povey"},
        {T::KaldiFilterbank, {}, {{"sample_scale", "sixteen_bit"}}, "sample scale is now times 32768"},
        {T::KaldiFilterbank, {}, {{"n_mels", "40"}}, "bands is now 40"},
        {T::Chroma, {}, {{"n_chroma", "24"}}, "classes is now 24; the model trained with 12"},
        {T::Chroma, {}, {{"tuning", "0.5"}}, "tuning is now 0.5"},
    };
    std::string missed, lost;
    for (const Case& c : cases) {
        const std::string got = change(c.trained, c.now, c.type);
        if (!Has(got, c.named)) missed += c.named + " (" + got + ") ";
        const auto kept = record(c.now, c.type);
        const auto json = cyxwiz::AudioPreparationToJson(kept);
        const auto read = cyxwiz::AudioPreparationFromJson(json);
        if (cyxwiz::AudioPreparationToJson(read) != json || !cyxwiz::AudioPreparationChange(kept, read).empty())
            lost += c.named + " ";
    }
    Check(missed.empty(), "every setting by its name " + missed);
    Check(lost.empty(), "every setting reads back from the file as it was " + lost);
    Check(Has(cyxwiz::AudioPreparationChange(record({}, T::MelSpectrogram), record({}, T::KaldiFilterbank)),
              "Kaldi Filterbank; the model trained with a Mel Spectrogram"),
          "another node: " + cyxwiz::AudioPreparationChange(record({}, T::MelSpectrogram), record({}, T::KaldiFilterbank)));
    const auto plain = cyxwiz::AudioPreparationToJson(record({}, T::MelSpectrogram)).at("feature");
    Check(!plain.contains("preemphasis") && !plain.contains("pcen") && !plain.contains("frame_values"),
          "a node without the settings records what it did before them");
}

void TestNoSound() {
    std::cout << "Speak and Mel to Audio need a Mel a sound can be made from\n";
    const auto why = [](const Params& feature) {
        const auto config = Read(feature, T::MelSpectrogram);
        return cyxwiz::MelIsNoSound(config.deltas, config.options);
    };
    Check(why({}).empty(), "a plain Mel is one");
    Check(Has(why({{"deltas", "delta"}}), "Set its Deltas to none") && Has(why({{"rms", "true"}}), "Extra values per frame") &&
              Has(why({{"scale", "pcen"}}), "PCEN") && Has(why({{"preemphasis", "0.97"}}), "Set its Pre-emphasis to 0"),
          "deltas, extra values, PCEN and pre-emphasis are each refused by name");
}

const cyxwiz::properties_view::SettingGroup* Group(const cyxwiz::properties_view::View& view, const std::string& name) {
    for (const auto& group : view.groups)
        if (group.name == name) return &group;
    return nullptr;
}

std::vector<std::string> Labels(const cyxwiz::properties_view::SettingGroup* group) {
    std::vector<std::string> labels;
    if (group)
        for (const auto& row : group->rows) labels.push_back(row.label);
    return labels;
}

std::string Joined(const std::vector<std::string>& labels) {
    std::string text;
    for (const auto& label : labels) text += (text.empty() ? "" : ", ") + label;
    return text;
}

void TestProperties() {
    std::cout << "Properties\n";
    using Names = std::vector<std::string>;
    const auto view = [](const Params& feature, T type) {
        const Graph g = GraphOf(feature, type);
        const auto node = std::find_if(g.nodes.begin(), g.nodes.end(), [type](const auto& n) { return n.type == type; });
        cyxwiz::properties_view::Inputs in;
        in.node = &*node;
        in.metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(type);
        in.nodes = &g.nodes;
        in.links = &g.links;
        return cyxwiz::properties_view::Build(in);
    };
    const auto groups = [](const cyxwiz::properties_view::View& v) {
        Names names;
        for (const auto& group : v.groups) names.push_back(group.name);
        return names;
    };
    const auto mel = view({}, T::MelSpectrogram);
    Check(groups(mel) == Names({"Frames", "Before the frames", "Mel bands", "Values", "Extra values per frame", "Deltas",
                                "Advanced settings"}),
          "a Mel's groups in the mockup's order: " + Joined(groups(mel)));
    const auto has = [](const Names& names, const std::string& name) {
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    const Names db = Labels(Group(mel, "Values"));
    const Names pcen = Labels(Group(view({{"scale", "pcen"}}, T::MelSpectrogram), "Values"));
    Check(has(db, "Top dB") && !has(db, "Bias"), "with dB: Top dB and none of PCEN's numbers (" + Joined(db) + ")");
    Check(!has(pcen, "Top dB") && has(pcen, "Gain") && has(pcen, "Bias") && has(pcen, "PCEN power") &&
              has(pcen, "Time constant (s)") && has(pcen, "Epsilon"),
          "with PCEN: its five numbers and no Top dB (" + Joined(pcen) + ")");
    Check(Labels(Group(mel, "Extra values per frame")) ==
                  Names({"Loudness (RMS)", "Zero crossings", "Spectral centroid", "Spectral bandwidth", "Spectral rolloff"}) &&
              has(Labels(Group(view({{"spectral_rolloff", "true"}}, T::MelSpectrogram), "Extra values per frame")), "Rolloff share"),
          "the rolloff's share is shown with the rolloff");
    const auto line = [&](const Params& feature, T type) {
        const auto v = view(feature, type);
        const auto* group = Group(v, "Extra values per frame");
        return group && group->notes.size() == 1 && group->notes[0].before_row == group->rows.size() ? group->notes[0].text
                                                                                                    : std::string();
    };
    Check(line({{"n_mels", "80"}, {"rms", "true"}, {"zero_crossings", "true"}}, T::MelSpectrogram) ==
              "The model reads 82 values per frame: 80 Mel bands and 2 extra values.",
          "the line under them: " + line({{"n_mels", "80"}, {"rms", "true"}, {"zero_crossings", "true"}}, T::MelSpectrogram));
    Check(line({}, T::MelSpectrogram) == "The model reads 12 values per frame: 12 Mel bands.", line({}, T::MelSpectrogram));
    Check(line({{"n_mfcc", "13"}, {"deltas", "delta_delta"}, {"rms", "true"}}, T::MFCC) ==
              "The model reads 40 values per frame: 13 coefficients, their deltas, delta-deltas and 1 extra value.",
          line({{"n_mfcc", "13"}, {"deltas", "delta_delta"}, {"rms", "true"}}, T::MFCC));
    Check(groups(view({}, T::KaldiFilterbank)) == Names({"Frames", "Mel bands", "Values"}) &&
              Labels(Group(view({}, T::KaldiFilterbank), "Frames")) ==
                  Names({"Length (ms)", "Shift (ms)", "Window",  // the group's word is not said again
                         "Pre-emphasis", "Remove each frame's mean",
                         "Only whole frames", "FFT length to a power of two"}),
          "Kaldi Filterbank: " + Joined(Labels(Group(view({}, T::KaldiFilterbank), "Frames"))));
    Check(groups(view({}, T::Chroma)) == Names({"Frames", "Pitch classes"}) &&
              Labels(Group(view({}, T::Chroma), "Pitch classes")) == Names({"Classes", "Tuning"}),
          "Chroma: " + Joined(groups(view({}, T::Chroma))));

    // The registry's defaults are what a node without the setting means.
    for (const T type : {T::KaldiFilterbank, T::Chroma, T::MelSpectrogram, T::Spectrogram, T::MFCC}) {
        const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(type);
        gui::MLNode bare, full;
        bare.type = full.type = type;
        if (metadata)
            for (const auto& param : metadata->parameters) full.parameters[param.name] = param.default_value;
        cyxwiz::AudioPreprocessingConfig a, b;
        const std::string wrong = cyxwiz::ReadAudioFeatureNode(bare, a) + cyxwiz::ReadAudioFeatureNode(full, b);
        a.has_feature_node = b.has_feature_node = true;
        const auto text = [](const cyxwiz::AudioPreprocessingConfig& c) {
            cyxwiz::AudioPreparation p;
            p.feature = c.feature_type;
            p.spec = c.spec;
            p.options = c.options;
            return cyxwiz::AudioPreparationToJson(p).dump();
        };
        Check(metadata && wrong.empty() && text(a) == text(b),
              std::string(cyxwiz::AudioFeatureName(a.feature_type)) + ": a new node's settings are the ones an absent setting means " + wrong);
    }
}

void TestTrains(const Entry& entry, const fs::path& root) {
    std::cout << "graphs with them train\n";
    const std::vector<std::pair<std::string, std::pair<T, Params>>> cases = {
        {"Kaldi Filterbank", {T::KaldiFilterbank, {{"n_mels", "23"}}}},
        {"Chroma", {T::Chroma, {}}},
        {"Mel, PCEN, pre-emphasis, extra values",
         {T::MelSpectrogram, With(kAllExtra, {{"scale", "pcen"}, {"preemphasis", "0.97"}, {"deltas", "delta"}})}},
    };
    for (const auto& [what, node] : cases) {
        auto config = CompiledWith(node.second, node.first);
        if (!config.is_valid) {
            Check(false, what + " compiles: " + ErrorsOf(config));
            continue;
        }
        config.epochs = 6;
        const auto trained = Train(entry, config, root / ("train_" + std::to_string(static_cast<int>(node.first))));
        Check(trained.error.empty() && trained.metrics.is_complete && std::isfinite(trained.metrics.train_loss) &&
                  trained.metrics.train_accuracy > 0.6f,
              what + ": the three tones are told apart (train accuracy " + std::to_string(trained.metrics.train_accuracy) + ", loss " +
                  std::to_string(trained.metrics.train_loss) + ") " + trained.error);
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_feature_options")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_options_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    try {
        const Entry entry = WriteClips(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, entry);
        TestCompile();
        TestValues();
        TestKeys(entry);
        TestThroughTheSet(entry);
        TestRecord();
        TestNoSound();
        TestProperties();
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
