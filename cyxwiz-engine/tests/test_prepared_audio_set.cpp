// The prepared audio set (prepared_audio_set.h): every recording of an audio
// Data Input decoded once, its features computed once (or, for a Random
// window or an Audio Augmentation's gain, noise or echo, the recording kept whole), kept in
// cache/audio and read by every later run of the same recordings and
// settings. Checked here: a second run decodes nothing; a changed file makes
// a new set; the set's features are the clip's own, computed alone, but for
// rounding; the decoding threads change nothing; a stop during the preparation
// leaves no file and cancels the run; a set over the device budget is read
// from the file with the same batches; a damaged or cut file is refused and
// made again, never read halfway; two preparations of the same set at once
// both end with it whole; Run Test and Local Debug read the set a run made.
// The Audio Augmentation (audio_augmentation.h, TOFIX251 251.9): the SNR the
// noise gives is the one drawn, gain is 10^(g / 20), the noise stays inside
// each clip's own samples and leaves a silent clip as it is, a clip's draws do
// not depend on its place in the batch, masks zero exactly the drawn bands and
// frames and never reach past a clip's own frames, and masks alone keep the
// features set.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_augmentation.h"
#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/sample_transform_history.h"
#include "../src/core/audio_features.h"
#include "../src/core/cache_prune.h"
#include "../src/core/data_budget.h"
#include "../src/core/device_data_budget.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/path_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/test_executor.h"
#include "../src/core/waveform_batch.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

#include <arrayfire.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace cyxwiz::test::audio_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

// Every message logged while it is alive; `on_line` sees each one as it comes.
class LogLines : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::function<void(const std::string&)> on_line;
    size_t Count(const std::string& text) {
        std::lock_guard<std::mutex> lock(lines_mutex_);
        return static_cast<size_t>(std::count_if(lines_.begin(), lines_.end(), [&](const std::string& line) {
            return line.find(text) != std::string::npos;
        }));
    }

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        const std::string line(msg.payload.data(), msg.payload.size());
        {
            std::lock_guard<std::mutex> lock(lines_mutex_);
            lines_.push_back(line);
        }
        if (on_line) on_line(line);
    }
    void flush_() override {}

private:
    std::mutex lines_mutex_;
    std::vector<std::string> lines_;
};

class LogCapture {
public:
    LogCapture() : sink_(std::make_shared<LogLines>()) { spdlog::default_logger()->sinks().push_back(sink_); }
    ~LogCapture() {
        auto& sinks = spdlog::default_logger()->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
    }
    LogLines& Lines() { return *sink_; }

private:
    std::shared_ptr<LogLines> sink_;
};

// The files of the folder (none when it is not there).
size_t FilesIn(const fs::path& folder, const std::string& part = {}) {
    std::error_code ec;
    if (!fs::is_directory(folder, ec)) return 0;
    size_t n = 0;
    for (const auto& item : fs::directory_iterator(folder, ec))
        if (item.is_regular_file() && item.path().filename().string().find(part) != std::string::npos) ++n;
    return n;
}

// `count` recordings in two classes, 0.2 s to 0.5 s; every third at 11025 Hz,
// the rest at the set's 8000 Hz.
Entry WriteSet(const fs::path& folder, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const int rate = i % 3 == 0 ? 11025 : kRate;
        const size_t samples = static_cast<size_t>(rate) * (2 + i % 4) / 10;
        cyxwiz::test::WriteAudio(folder / (i % 2 ? "high" : "low") / ("r" + std::to_string(i) + ".wav"),
                                 cyxwiz::test::kWav, rate,
                                 cyxwiz::test::Tone(samples, (i % 2 ? 1500.0 : 400.0) + 13.0 * static_cast<double>(i), rate,
                                                    0.1 + 0.02 * static_cast<double>(i % 10)));
    }
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = 0.3f;  // 2400 samples: longer than some recordings, shorter than others
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

cyxwiz::AudioPreprocessingConfig Mel() {
    cyxwiz::AudioPreprocessingConfig settings;
    settings.has_feature_node = true;
    settings.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    settings.spec.n_fft = 256;
    settings.spec.hop_length = 128;
    settings.spec.n_mels = static_cast<int>(kMels);
    settings.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    return settings;
}

cyxwiz::PreparedAudioSpec SpecOf(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features) {
    cyxwiz::PreparedAudioSpec spec;
    spec.kind = cyxwiz::PreparedAudioKindFor(entry.clip_mode, features);
    spec.sample_rate = entry.target_sr;
    spec.clip_mode = entry.clip_mode;
    spec.clip_samples = cyxwiz::AudioSetClipSamples(entry);
    spec.features = features;
    return spec;
}

// Each row's stored values, by manifest row.
std::vector<std::vector<float>> Rows(const cyxwiz::PreparedAudioSet& set) {
    std::vector<std::vector<float>> rows;
    for (size_t i = 0; i < set.Count(); ++i)
        rows.emplace_back(set.Values(i), set.Values(i) + static_cast<size_t>(set.Length(i)) * set.Bins());
    return rows;
}

// One clip's features (or whole waveform) computed alone, from its file.
std::vector<float> Direct(const Entry& entry, const cyxwiz::PreparedAudioSpec& spec, size_t row) {
    const cyxwiz::AudioManifestRow& recording = entry.manifest->rows[row];
    const bool features = spec.kind == cyxwiz::PreparedAudioKind::Features;
    const bool whole = !features || spec.clip_mode == cyxwiz::AudioClipMode::Whole;
    const int64_t total = cyxwiz::RecordingSamples(recording, spec.sample_rate);
    const cyxwiz::AudioClipWindow window =
        whole ? cyxwiz::AudioClipWindow{0, total}
              : cyxwiz::AudioClipWindowOf(spec.clip_mode, total, spec.clip_samples, false, 0, static_cast<int64_t>(row));
    int64_t skip = 0;
    const cyxwiz::AudioData clip =
        cyxwiz::ReadClipWindow(entry.folder_path / cyxwiz::PathFromText(recording.path), recording.sample_rate, window.first,
                               whole ? 0 : window.samples, spec.sample_rate, skip);
    if (!clip.valid) throw std::runtime_error("cannot read " + recording.path);
    int64_t own =
        cyxwiz::audio::ResampledLength(static_cast<int64_t>(clip.samples.size()), clip.sample_rate, spec.sample_rate) - skip;
    cyxwiz::AudioPreprocessingConfig node = spec.features;
    node.clip_mode = spec.clip_mode;
    int64_t samples = own;
    if (!whole) samples = spec.clip_samples;
    if (features && whole) samples = std::max(own, cyxwiz::MinimumClipSamples(cyxwiz::AudioFeatureSpecOf(node, spec.sample_rate)));
    own = std::min(own, samples);
    const cyxwiz::WaveformBatch waves =
        cyxwiz::MakeWaveformBatch("test", {clip}, {static_cast<int64_t>(row)}, spec.sample_rate, samples, {skip});
    if (!features) {
        const float* v = waves.waveform.ReadData<float>();
        return std::vector<float>(v, v + own);
    }
    std::vector<int32_t> frames;
    const af::array computed =
        cyxwiz::ComputeAudioFeatures(waves.waveform, {static_cast<int32_t>(own)}, spec.sample_rate, node, frames);
    std::vector<float> host(static_cast<size_t>(computed.elements()));
    computed.as(f32).host(host.data());
    host.resize(static_cast<size_t>(frames.at(0)) * static_cast<size_t>(computed.dims(0)));
    return host;
}

// Every batch of a pass over the Train part, in order.
std::vector<float> Pass(cyxwiz::AudioDatasetBatcher& batcher) {
    std::vector<float> values;
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        const auto batch = batcher.GetNextBatch();
        if (batch.size == 0) break;
        const float* v = batch.data.ReadData<float>();
        values.insert(values.end(), v, v + batch.data.NumElements());
    }
    return values;
}

const cyxwiz::SampleSplitSettings kAllTrain{1.0f, 0.0f, 0.0f, false, 5};

std::unique_ptr<cyxwiz::AudioDatasetBatcher> Batcher(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features,
                                                     int batch_size = 5) {
    auto batcher = std::make_unique<cyxwiz::AudioDatasetBatcher>(entry, features, batch_size, kAllTrain, false, 5);
    batcher->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    return batcher;
}

// An Audio Augmentation with gain and noise (`waveforms`) and/or masks.
cyxwiz::AudioPreprocessingConfig Augmented(bool waveforms, bool masks) {
    cyxwiz::AudioPreprocessingConfig settings = Mel();
    settings.has_augmentation = true;
    cyxwiz::AudioAugmentationSpec& spec = settings.augmentation;
    spec.gain_probability = spec.noise_probability = waveforms ? 1.0f : 0.0f;
    spec.freq_mask_probability = spec.time_mask_probability = masks ? 1.0f : 0.0f;
    return settings;
}

// Head and Centre keep fixed rows of the length cap's frames, Whole each
// clip's own; Random and an augmentation's gain, noise or echo keep whole
// recordings; masks alone keep the features. Each row is
// the clip's own, computed alone from its file. The set computes its clips
// together, and MKL on an AVX2 or AVX-512 CPU rounds a clip of a batch
// otherwise than the clip alone: at most 4.5e-8 measured on the waveforms and
// 0.0013 dB on the features (the weakest bins of a Spectrogram).
void TestStoreIsTheClips(const fs::path& root, Entry entry) {
    std::cout << "the set holds each clip's own features\n";
    cyxwiz::SetProjectCacheRoot(root / "project_store");
    const fs::path cache = root / "project_store" / "cache" / "audio";
    struct Case {
        cyxwiz::AudioClipMode mode;
        cyxwiz::AudioFeatureType type;
        int augment;  // 0: none, 1: gain and noise, 2: masks alone
        cyxwiz::PreparedAudioKind kind;
        cyxwiz::AudioDeltas deltas = cyxwiz::AudioDeltas::None;
    };
    const Case cases[] = {
        {cyxwiz::AudioClipMode::Head, cyxwiz::AudioFeatureType::MelSpectrogram, 0, cyxwiz::PreparedAudioKind::Features},
        {cyxwiz::AudioClipMode::Centre, cyxwiz::AudioFeatureType::Spectrogram, 0, cyxwiz::PreparedAudioKind::Features},
        {cyxwiz::AudioClipMode::Whole, cyxwiz::AudioFeatureType::MFCC, 0, cyxwiz::PreparedAudioKind::Features},
        {cyxwiz::AudioClipMode::Random, cyxwiz::AudioFeatureType::MelSpectrogram, 0, cyxwiz::PreparedAudioKind::Waveform},
        {cyxwiz::AudioClipMode::Head, cyxwiz::AudioFeatureType::MelSpectrogram, 1, cyxwiz::PreparedAudioKind::Waveform},
        {cyxwiz::AudioClipMode::Head, cyxwiz::AudioFeatureType::MelSpectrogram, 2, cyxwiz::PreparedAudioKind::Features},
        // Deltas over each clip's own frames: a recording shorter than the
        // cap (Head) and whole clips of different lengths.
        {cyxwiz::AudioClipMode::Head, cyxwiz::AudioFeatureType::MFCC, 0, cyxwiz::PreparedAudioKind::Features,
         cyxwiz::AudioDeltas::DeltaDelta},
        {cyxwiz::AudioClipMode::Whole, cyxwiz::AudioFeatureType::MelSpectrogram, 0, cyxwiz::PreparedAudioKind::Features,
         cyxwiz::AudioDeltas::Delta},
    };
    for (const Case& c : cases) {
        entry.clip_mode = c.mode;
        cyxwiz::AudioPreprocessingConfig features = c.augment ? Augmented(c.augment == 1, c.augment == 2) : Mel();
        features.feature_type = c.type;
        if (c.type == cyxwiz::AudioFeatureType::MFCC) features.spec.n_mfcc = 8;
        features.deltas = c.deltas;
        const auto spec = SpecOf(entry, features);
        const auto prepared = cyxwiz::PrepareAudioSet(entry, spec);
        const std::string name = std::string(cyxwiz::AudioClipModeWord(c.mode)) + " " + cyxwiz::AudioFeatureName(c.type) +
                                 (c.augment == 1 ? " with gain and noise" : c.augment == 2 ? " with masks" : "") +
                                 (c.deltas == cyxwiz::AudioDeltas::Delta        ? " with deltas"
                                  : c.deltas == cyxwiz::AudioDeltas::DeltaDelta ? " with deltas and delta-deltas"
                                                                                : "");
        if (!prepared.set) {
            Check(false, name + ": prepared (" + prepared.error + ")");
            continue;
        }
        const auto& set = *prepared.set;
        const auto usable = entry.manifest->UsableRows();
        bool same = set.Kind() == c.kind && set.Count() == usable.size();
        size_t first_differing = 0;
        std::string difference;
        for (size_t i = 0; same && i < usable.size(); ++i) {
            const std::vector<float> direct = Direct(entry, spec, usable[i]);
            const size_t stored = static_cast<size_t>(set.Length(i)) * set.Bins();
            same = set.RowId(i) == static_cast<int64_t>(usable[i]) && direct.size() == stored;
            size_t values = 0;
            float worst = 0.0f;
            bool finite = true;
            for (size_t v = 0; v < std::min(direct.size(), stored); ++v) {
                const float apart = std::fabs(direct[v] - set.Values(i)[v]);
                finite = finite && std::isfinite(apart);
                values += apart != 0.0f ? 1 : 0;
                worst = std::max(worst, apart);
            }
            same = same && finite && worst <= (c.kind == cyxwiz::PreparedAudioKind::Features ? 0.01f : 1e-6f);
            if (same) continue;
            first_differing = usable[i];
            std::ostringstream text;
            text << ": " << values << " of " << stored << " values, at most " << worst << " apart";
            difference = direct.size() == stored ? text.str() : ": its length";
        }
        Check(same, name + ": " + cyxwiz::PreparedAudioKindWord(set.Kind()) + " rows equal the clips computed alone" +
                        (same ? std::string() : " (row " + std::to_string(first_differing) + " differs" + difference + ")"));
        Check(c.kind != cyxwiz::PreparedAudioKind::Features || c.mode == cyxwiz::AudioClipMode::Whole ||
                  set.FixedFrames() > 0,
              name + ": " + (set.FixedFrames() > 0 ? "fixed rows" : "rows of each clip's own length"));
    }
    // A waveform set is the recordings, whatever the window and the features.
    entry.clip_mode = cyxwiz::AudioClipMode::Random;
    auto random = SpecOf(entry, Mel());
    auto other = random;
    other.clip_samples = random.clip_samples / 2;
    other.features.spec.n_fft = 128;
    const std::string device = cyxwiz::PreparedAudioDeviceId();
    Check(cyxwiz::PreparedAudioSetKey(entry, random, device) == cyxwiz::PreparedAudioSetKey(entry, other, device),
          "Random windows of any length and any features read one waveform set");
    {
        // A features set's key: the deltas and their window are settings of it;
        // a window without deltas is not.
        entry.clip_mode = cyxwiz::AudioClipMode::Head;
        const auto key = [&](cyxwiz::AudioDeltas deltas, int window) {
            auto features = Mel();
            features.deltas = deltas;
            features.delta_win_length = window;
            return cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, features), device);
        };
        const std::string none = key(cyxwiz::AudioDeltas::None, 5), delta = key(cyxwiz::AudioDeltas::Delta, 5),
                          both = key(cyxwiz::AudioDeltas::DeltaDelta, 5), wider = key(cyxwiz::AudioDeltas::Delta, 9);
        Check(none == key(cyxwiz::AudioDeltas::None, 9) && none != delta && delta != both && delta != wider && both != wider,
              "a features set's key changes with the deltas and their window, and not with a window without deltas");
    }
    {
        entry.clip_mode = cyxwiz::AudioClipMode::Head;
        auto augmented = Batcher(entry, Augmented(true, false));
        augmented->TracePrefix(1);
        const auto batch = augmented->GetNextBatch();
        Check(batch.trace && batch.trace->origin.reader==cyxwiz::backward_history::ReaderKind::Audio &&
              batch.trace->origin.first_draw==0 && batch.trace->rows==batch.row_ids &&
              !batch.trace->steps.empty() && batch.trace->steps.front().name=="Waveform augmentation" &&
              batch.trace->steps.front().decisions.size()==batch.size &&
              batch.trace->steps.front().decisions.front()!="Draw unavailable",
              "waveform decisions captured on the actual batch in draw order");
        Check(augmented->PreparedSet() && augmented->PreparedSet()->Kind() == cyxwiz::PreparedAudioKind::Waveform &&
                  batch.size == 5 && batch.data.Shape() == std::vector<size_t>({5, augmented->FeatureShape().frames, kMels}),
              "a run with gain and noise reads the waveform set and computes each batch's features");
    }
    Check(cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, Augmented(false, true)), device) ==
              cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, Mel()), device),
          "masks alone read the features set of the same graph without them");
    entry.clip_mode = cyxwiz::AudioClipMode::Head;
    auto head = SpecOf(entry, Mel());
    auto wider = head;
    wider.features.spec.n_mels = 10;
    Check(cyxwiz::PreparedAudioSetKey(entry, head, device) != cyxwiz::PreparedAudioSetKey(entry, wider, device) &&
              cyxwiz::PreparedAudioSetKey(entry, head, device) != cyxwiz::PreparedAudioSetKey(entry, head, device + "x"),
          "another feature setting or another device is another feature set");
    Check(FilesIn(cache, ".tmp") == 0, "no temporary file is left");
}

// A waveform input (no feature node, TOFIX251 251.10d) reads the recordings
// whole at the rate: the waveform kind in every clip mode, the one waveform
// set a Random window or gain and noise read (one key), each row the
// recording's own samples, and Head batches of [clips, cap, 1]. Catches:
// PreparedAudioKindFor forgetting the waveform input (a features set of
// feature type None), a key that splits the waveform sets, a waveform batch
// shaped as [1, samples].
void TestWaveformInput(const fs::path& root, Entry entry) {
    std::cout << "a waveform input reads the waveform set\n";
    cyxwiz::SetProjectCacheRoot(root / "project_waveform");
    const cyxwiz::AudioPreprocessingConfig waveform{};  // no feature node
    const std::string device = cyxwiz::PreparedAudioDeviceId();
    entry.clip_mode = cyxwiz::AudioClipMode::Random;
    const std::string waveform_key = cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, Mel()), device);
    for (const auto mode : {cyxwiz::AudioClipMode::Head, cyxwiz::AudioClipMode::Centre, cyxwiz::AudioClipMode::Random,
                            cyxwiz::AudioClipMode::Whole}) {
        entry.clip_mode = mode;
        const auto spec = SpecOf(entry, waveform);
        Check(cyxwiz::PreparedAudioKindFor(mode, waveform) == cyxwiz::PreparedAudioKind::Waveform &&
                  cyxwiz::PreparedAudioSetKey(entry, spec, device) == waveform_key,
              std::string(cyxwiz::AudioClipModeWord(mode)) +
                  " clips with no feature node: the waveform kind, the waveform set's key");
    }
    entry.clip_mode = cyxwiz::AudioClipMode::Head;
    const auto spec = SpecOf(entry, waveform);
    const auto prepared = cyxwiz::PrepareAudioSet(entry, spec);
    if (!prepared.set) {
        Check(false, "the waveform set is prepared (" + prepared.error + ")");
        return;
    }
    const auto& set = *prepared.set;
    const auto usable = entry.manifest->UsableRows();
    float worst = 0.0f;
    bool lengths = set.Kind() == cyxwiz::PreparedAudioKind::Waveform && set.Bins() == 1 && set.Count() == usable.size();
    for (size_t i = 0; lengths && i < usable.size(); ++i) {
        const std::vector<float> direct = Direct(entry, spec, usable[i]);
        lengths = static_cast<size_t>(set.Length(i)) == direct.size();
        for (size_t v = 0; lengths && v < direct.size(); ++v)
            worst = std::max(worst, std::fabs(direct[v] - set.Values(i)[v]));
    }
    std::printf("    waveform set: %zu rows, worst %.2e from the recordings read alone\n", set.Count(),
                static_cast<double>(worst));
    Check(lengths && worst <= 1e-6f, "the waveform set's rows are the recordings' own samples, one value a step");
    auto batcher = Batcher(entry, waveform);
    const auto batch = batcher->GetNextBatch();
    const auto cap = static_cast<size_t>(cyxwiz::AudioSetClipSamples(entry));
    Check(batcher->PreparedSet() && batcher->PreparedSet()->Kind() == cyxwiz::PreparedAudioKind::Waveform &&
              batch.size == 5 && batch.data.Shape() == std::vector<size_t>({5, cap, 1}),
          "a Head batch with no feature node is [5, " + std::to_string(cap) + ", 1] from the waveform set");
}

// Centre windows of recordings at another rate (TOFIX251 251.10d audit 2): a
// features set reads each window from the block before it that the resampling
// filter reaches and leaves the extra samples out, so its clip is the whole
// recording resampled, cut at the window: the clip a waveform set (gain or
// noise on) cuts. Both kinds of set give a run the same Validation and Test
// clips. Compared at 44100 -> 16000 and 11025 -> 8000 Hz to 1e-6, and one
// sample later the window differs (its first sample is exactly placed).
// Fail-first: the features set read from the window's first sample truncated
// to the file's rate and resampled the window without the filter's left
// context.
void TestCentreAtAnotherRate(const fs::path& root) {
    std::cout << "Centre windows at another rate\n";
    for (const auto& [file_rate, rate] : {std::pair<int, int>{44100, 16000}, std::pair<int, int>{11025, 8000}}) {
        const fs::path folder = root / ("centre_" + std::to_string(file_rate));
        for (size_t i = 0; i < 3; ++i) {
            const size_t samples = static_cast<size_t>(file_rate) * (7 + 3 * i) / 10 + 17 * i;
            std::vector<float> wave = cyxwiz::test::Tone(samples, 0.27 * rate + 31.0 * static_cast<double>(i), file_rate, 0.3);
            const std::vector<float> low = cyxwiz::test::Tone(samples, 0.05 * rate, file_rate, 0.2);
            for (size_t k = 0; k < samples; ++k) wave[k] += low[k];
            cyxwiz::test::WriteAudio(folder / (i % 2 ? "high" : "low") / ("c" + std::to_string(i) + ".wav"),
                                     cyxwiz::test::kWav, file_rate, wave);
        }
        Entry entry;
        entry.folder_path = folder;
        entry.target_sr = rate;
        entry.max_duration = 0.5f;  // shorter than every recording
        entry.clip_mode = cyxwiz::AudioClipMode::Centre;
        cyxwiz::LoadAudioManifest(entry);
        cyxwiz::SetProjectCacheRoot(root / ("project_centre_" + std::to_string(file_rate)));
        const std::string pair = std::to_string(file_rate) + " -> " + std::to_string(rate) + " Hz";
        const auto prepared = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, Augmented(true, false)));
        if (!prepared.set) {
            Check(false, pair + ": the waveform set is prepared (" + prepared.error + ")");
            continue;
        }
        const auto& set = *prepared.set;
        const auto usable = entry.manifest->UsableRows();
        const int64_t cap = cyxwiz::AudioSetClipSamples(entry);
        bool read = set.Kind() == cyxwiz::PreparedAudioKind::Waveform && set.Count() == usable.size() && usable.size() == 3;
        double worst = 0.0, one_later = 0.0;
        for (size_t i = 0; read && i < usable.size(); ++i) {
            const cyxwiz::AudioManifestRow& recording = entry.manifest->rows[usable[i]];
            const cyxwiz::AudioClipWindow window = cyxwiz::AudioClipWindowOf(
                cyxwiz::AudioClipMode::Centre, set.Length(i), cap, false, 0, static_cast<int64_t>(usable[i]));
            int64_t skip = 0;
            const cyxwiz::AudioData clip = cyxwiz::ReadClipWindow(folder / cyxwiz::PathFromText(recording.path),
                                                                  recording.sample_rate, window.first, window.samples, rate, skip);
            read = clip.valid && window.first > 0 && window.samples == cap && window.first + cap < set.Length(i);
            if (!read) break;
            const cyxwiz::WaveformBatch waves =
                cyxwiz::MakeWaveformBatch("test", {clip}, {static_cast<int64_t>(usable[i])}, rate, cap, {skip});
            const float* got = waves.waveform.ReadData<float>();
            const float* whole = set.Values(i) + window.first;
            for (int64_t k = 0; k < cap; ++k) {
                worst = std::max(worst, std::fabs(static_cast<double>(got[k]) - whole[k]));
                one_later = std::max(one_later, std::fabs(static_cast<double>(got[k]) - whole[k + 1]));
            }
        }
        std::printf("    %s: Centre windows %.2e from the whole recordings resampled (%.2e one sample later)\n",
                    pair.c_str(), worst, one_later);
        Check(read && worst <= 1e-6 && one_later > 1e-2,
              pair + ": a Centre window read for a features set equals the whole recording resampled, cut there");
    }
}

// A second run decodes nothing. Its batches are the set's: a file rewritten
// with other sound of the same size and time stamp is not read again.
void TestSecondRunDecodesNothing(const fs::path& root, const Entry& entry) {
    std::cout << "a second run decodes nothing\n";
    cyxwiz::SetProjectCacheRoot(root / "project_again");
    auto first = Batcher(entry, Mel());
    first->PrepareData();
    const std::vector<float> batches = Pass(*first);
    Check(first->DecodedRecordings() == entry.manifest->UsableRows().size(),
          "the first run decodes each recording once (" + std::to_string(first->DecodedRecordings()) + ")");
    first.reset();
    {
        // A per-bin Normalize's fit, from a batcher that prepared nothing yet:
        // it reads the set.
        auto fitting = Batcher(entry, Mel());
        cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
        transform.normalize = true;
        transform.statistics = "per_bin";
        fitting->SetRoleTransform(transform);
        const auto steps = fitting->PrepareFittedSteps({}, true);
        Check(steps.size() == 1 && fitting->BinStatistics().has_value() && fitting->DecodedRecordings() == 0,
              "the per-bin fit reads the set and decodes nothing (" + std::to_string(fitting->DecodedRecordings()) + ")");
    }

    const fs::path file = entry.folder_path / cyxwiz::PathFromText(entry.manifest->rows[1].path);
    const auto stamp = fs::last_write_time(file);
    const auto bytes = fs::file_size(file);
    const int rate = entry.manifest->rows[1].sample_rate;
    cyxwiz::test::WriteAudio(file, cyxwiz::test::kWav, rate,
                             cyxwiz::test::Tone(static_cast<size_t>(entry.manifest->rows[1].frames), 3000.0, rate, 0.7));
    fs::last_write_time(file, stamp);
    Check(fs::file_size(file) == bytes, "the rewritten file keeps its size");

    Entry again = entry;
    cyxwiz::LoadAudioManifest(again);
    Check(again.manifest->fingerprint == entry.manifest->fingerprint, "the recordings look as they were");
    LogCapture log;
    auto second = Batcher(again, Mel());
    second->PrepareData();
    Check(second->DecodedRecordings() == 0 && log.Lines().Count("Reading the ") == 1,
          "the second run decodes nothing and reads the set (" + std::to_string(second->DecodedRecordings()) + " decoded)");
    Check(Pass(*second) == batches, "its batches are the first run's");
}

// Project changes during feature computation must not redirect pruning.
void TestProjectSwitch(const fs::path& root, const Entry& entry) {
    const auto first = root / "source";
    const auto other = root / "other";
    for (const auto& project : {first, other}) {
        const auto stale = project / "cache/audio/old.cyxaudio";
        fs::create_directories(stale.parent_path());
        std::ofstream(stale) << "old";
        fs::last_write_time(stale, fs::file_time_type::clock::now() - std::chrono::hours(24 * 60));
    }
    cyxwiz::SetProjectCacheRoot(first);
    const auto result = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, Mel()), 1, [&](size_t, size_t) {
        cyxwiz::SetProjectCacheRoot(other);
        return true;
    });
    Check(result.set && result.set->Path().parent_path() == first / "cache/audio" &&
              cyxwiz::ProjectCacheDir("audio") == other / "cache/audio" &&
              !fs::exists(first / "cache/audio/old.cyxaudio") && fs::exists(other / "cache/audio/old.cyxaudio"),
          "audio preparation prunes only its original project after a switch: " + result.error);
}

// Touching one file (its write time) is another set of recordings: the run
// made from the old list refuses, and loading them again prepares again.
void TestTouchedFile(const fs::path& root, Entry entry) {
    std::cout << "a touched file makes a new set\n";
    cyxwiz::SetProjectCacheRoot(root / "project_touch");
    const auto spec = SpecOf(entry, Mel());
    const auto first = cyxwiz::PrepareAudioSet(entry, spec);
    Check(first.set && !first.from_cache && first.decoded == entry.manifest->UsableRows().size(), "prepared");
    const auto cached = cyxwiz::PrepareAudioSet(entry, spec);
    Check(cached.set && cached.from_cache && cached.decoded == 0, "the same recordings and settings open the set");
    const fs::path file = entry.folder_path / cyxwiz::PathFromText(entry.manifest->rows[2].path);
    fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(5));
    std::string refused;
    try {
        Batcher(entry, Mel());
    } catch (const std::exception& e) {
        refused = e.what();
    }
    Check(Has(refused, "not those that were loaded"), "a run of the old list refuses: " + refused);
    cyxwiz::LoadAudioManifest(entry);
    const auto touched = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, Mel()));
    Check(touched.set && !touched.from_cache && touched.decoded == entry.manifest->UsableRows().size() &&
              touched.set->Key() != first.set->Key(),
          "loading them again prepares a new set (" + std::to_string(touched.decoded) + " decoded)");
}

// The decoding threads change nothing: 0 (every core), 1 and 8.
void TestThreads(const fs::path& root, const Entry& entry) {
    std::cout << "the same set whatever the number of decoding threads\n";
    std::vector<std::vector<float>> first;
    for (const int threads : {0, 1, 8}) {
        cyxwiz::SetProjectCacheRoot(root / ("project_threads_" + std::to_string(threads)));
        const auto prepared = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, Mel()), threads);
        if (!prepared.set || prepared.from_cache) {
            Check(false, std::to_string(threads) + " threads: prepared (" + prepared.error + ")");
            continue;
        }
        const auto rows = Rows(*prepared.set);
        if (first.empty()) first = rows;
        Check(rows == first, std::to_string(threads) + " threads");
    }
}

// A stop during the preparation ends it and leaves no file, from the call and
// from a run (cancelled, not failed).
void TestStop(const fs::path& root) {
    std::cout << "a stop during the preparation\n";
    const fs::path folder = root / "many";
    for (size_t i = 0; i < 300; ++i)
        cyxwiz::test::WriteAudio(folder / (i % kClasses == 0 ? "a" : i % kClasses == 1 ? "b" : "c") /
                                     ("m" + std::to_string(i) + ".wav"),
                                 cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(1200 + i, 300.0 * static_cast<double>(1 + i % kClasses), kRate));
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = 0.15f;
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::SetProjectCacheRoot(root / "project_stop");
    const fs::path cache = root / "project_stop" / "cache" / "audio";
    size_t calls = 0, last_done = 0;
    // While the set is written, its own path holds nothing: a reader never
    // opens a part-written set (it goes to a temporary file, renamed at the end).
    const fs::path final_path =
        cyxwiz::PreparedAudioSetPath(cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, Mel()), cyxwiz::PreparedAudioDeviceId()));
    bool aside = false, fits = false;
    const auto stopped = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, Mel()), 0, [&](size_t done, size_t) {
        ++calls;
        last_done = done;
        aside = !fs::exists(final_path) && FilesIn(cache, ".tmp.") == 1;
        for (const auto& item : fs::directory_iterator(cache))
            if (item.path().filename().string().find(".tmp.") != std::string::npos)
                fits = item.path().native().size() <= final_path.native().size();
        return false;
    });
    Check(aside, "while it is written the set's own path holds nothing; a temporary file beside it does");
    Check(!stopped.set && stopped.error == "stopped" && calls == 1 && last_done < 300,
          "the call ends at the first chunk (" + std::to_string(last_done) + " of 300)");
    Check(fits, "the temporary path fits whenever the final cache path fits");
    Check(FilesIn(cache, ".arrow") == 0 && FilesIn(cache, ".tmp.") == 0, "Stop removes the temporary file");

    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("audio_stop", entry);
    auto config = Compile(AudioGraph("audio_stop", {{T::Flatten, {}}, {T::Dense, kScores}}));
    LogCapture log;
    cyxwiz::TrainingExecutor* running = nullptr;
    log.Lines().on_line = [&](const std::string& line) {
        if (running && Has(line, "Preparing audio:")) running->Stop();
    };
    const Trained trained = Train(entry, config, root / "stop_run", [&](cyxwiz::TrainingExecutor& executor) { running = &executor; });
    log.Lines().on_line = nullptr;
    Check(trained.error.empty() && trained.metrics.terminal_status == "cancelled",
          "Stop during the preparation cancels the run (" + trained.metrics.terminal_status + " " + trained.error + ")");
    Check(log.Lines().Count("Preparing audio:") >= 1 && FilesIn(cache, ".arrow") == 0 && FilesIn(cache, ".tmp") == 0,
          "after the preparation began, and no set or temporary file is left");

    // Run Test's first preparation (no run made the set): its Stop ends it too.
    cyxwiz::SetProjectCacheRoot(root / "project_stop_test");
    const fs::path test_cache = root / "project_stop_test" / "cache" / "audio";
    cyxwiz::TestExecutor tester(config, cyxwiz::AudioTrainingRecipe(entry).make_test);
    const size_t preparing = log.Lines().Count("Preparing audio:");
    log.Lines().on_line = [&](const std::string& line) {
        if (Has(line, "Preparing audio:")) tester.Stop();
    };
    tester.Test(4);
    log.Lines().on_line = nullptr;
    const cyxwiz::TestingMetrics tested = tester.GetMetrics();
    Check(log.Lines().Count("Preparing audio:") > preparing && !tested.is_complete &&
              Has(tested.status_message, "stopped while the data was being prepared"),
          "Stop during Run Test's preparation ends the test as stopped (" + tested.status_message + ")");
    Check(FilesIn(test_cache, ".arrow") == 0 && FilesIn(test_cache, ".tmp") == 0,
          "and leaves no set or temporary file (" + std::to_string(FilesIn(test_cache, ".arrow")) + " sets)");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("audio_stop");
}

// On ArrayFire's CPU backend the set is read from the file. On a GPU it stays
// on the device within the budget, and a set over the budget is read from the
// file batch by batch: the same batches.
void TestOverBudget(const fs::path& root, const Entry& entry) {
    std::cout << "a set over the device budget\n";
    cyxwiz::SetProjectCacheRoot(root / "project_budget");
    auto resident = Batcher(entry, Mel());
    const std::vector<float> on_device = Pass(*resident);
    if (af::getActiveBackend() == AF_BACKEND_CPU) {
        Check(!resident->SetOnDevice(), "on the CPU each batch is read from the file");
        return;  // the gathers from a resident set: TestGatherPreparedRows
    }
    if (cyxwiz::ActiveDeviceMemoryBytes() == 0) {  // ArrayFire's oneAPI does not say
        Check(!resident->SetOnDevice(), "a device of unknown memory keeps nothing: each batch is read from the file");
        return;
    }
    Check(resident->SetOnDevice(), "a set within the budget stays on the device");
    cyxwiz::SetDataBudgetBytes(64);  // under any set, on any backend's share of it
    const bool small = cyxwiz::ResidentDataBudgetBytes() < resident->PreparedSet()->TotalValues() * sizeof(float);
    LogCapture log;
    auto mapped = Batcher(entry, Mel());
    const std::vector<float> from_file = Pass(*mapped);
    cyxwiz::SetDataBudgetBytes(0);
    Check(!small || (!mapped->SetOnDevice() && log.Lines().Count("over the device budget") == 1),
          "over the budget it is read from the file");
    Check(from_file == on_device, "with the same batches");
}

// A damaged or cut file is refused, named, and made again: never read halfway.
void TestDamagedFile(const fs::path& root, const Entry& entry) {
    std::cout << "a damaged or cut file\n";
    cyxwiz::SetProjectCacheRoot(root / "project_damage");
    const auto spec = SpecOf(entry, Mel());
    std::vector<std::vector<float>> rows;
    fs::path path;
    std::string key;
    {
        const auto made = cyxwiz::PrepareAudioSet(entry, spec);
        if (!made.set) {
            Check(false, "prepared (" + made.error + ")");
            return;
        }
        rows = Rows(*made.set);
        path = made.set->Path();
        key = made.set->Key();
    }
    const auto size = fs::file_size(path);
    const auto damage = [&](const std::string& name, const std::function<void()>& change) {
        change();
        std::string why;
        const auto opened = cyxwiz::PreparedAudioSet::Open(path, key, entry.manifest->rows.size(), &why);
        Check(!opened && !why.empty(), name + " is refused: " + why);
        LogCapture log;
        const auto again = cyxwiz::PrepareAudioSet(entry, spec);
        Check(again.set && !again.from_cache && again.decoded == entry.manifest->UsableRows().size() &&
                  Rows(*again.set) == rows && log.Lines().Count("preparing again") == 1,
              name + ": the set is made again, the same");
    };
    damage("a file cut in half", [&] { fs::resize_file(path, size / 2); });
    damage("a file with one value changed", [&] {
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(static_cast<std::streamoff>(size / 2));
        char byte = 0;
        file.read(&byte, 1);
        file.seekp(static_cast<std::streamoff>(size / 2));
        byte = static_cast<char>(byte ^ 0x5A);
        file.write(&byte, 1);
    });
    damage("a file of the wrong key", [&] {
        Entry other = entry;
        auto wider = spec;
        wider.features.spec.n_mels = 10;
        const auto made = cyxwiz::PrepareAudioSet(other, wider);
        if (made.set) fs::copy_file(made.set->Path(), path, fs::copy_options::overwrite_existing);
    });
}

// Two preparations of the same set at once (two runs): each ends with the
// whole set, and one file is left.
void TestTwoAtOnce(const fs::path& root, const Entry& entry) {
    std::cout << "two preparations of the same set at once\n";
    cyxwiz::SetProjectCacheRoot(root / "project_two");
    const fs::path cache = root / "project_two" / "cache" / "audio";
    const auto spec = SpecOf(entry, Mel());
    const af::Backend backend = af::getActiveBackend();
    const int device = af::getDevice();
    cyxwiz::PreparedAudioResult results[2];
    // Bring both writers to the final chunk before either publishes. Bound
    // the wait so a failed peer cannot hang the suite.
    std::mutex mutex;
    std::condition_variable ready;
    int staged = 0;
    const auto together = [&](size_t done, size_t total) {
        if (done != total) return true;
        std::unique_lock<std::mutex> lock(mutex);
        ++staged;
        ready.notify_all();
        return ready.wait_for(lock, std::chrono::seconds(15), [&] { return staged == 2; });
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < 2; ++t)
        threads.emplace_back([&, t] {
            af::setBackend(backend);
            af::setDevice(device);
            results[t] = cyxwiz::PrepareAudioSet(entry, spec, 2, together);
        });
    for (auto& thread : threads) thread.join();
    Check(staged == 2, "two writers reach publication together");
    Check(results[0].set && results[1].set && Rows(*results[0].set) == Rows(*results[1].set),
          "both have the whole set (" + results[0].error + results[1].error + ")");
    Check(FilesIn(cache, ".arrow") == 1 && FilesIn(cache, ".tmp") == 0, "one set file is left, no temporary file");
    const auto later = cyxwiz::PrepareAudioSet(entry, spec);
    Check(results[0].set && later.set && later.from_cache && Rows(*later.set) == Rows(*results[0].set),
          "a later run opens it");
}

// A project folder named outside ASCII (outside the Windows code page): the
// set is written, renamed, opened again and kept by Clear while it is open.
void TestFolderNamedOutsideAscii(const fs::path& root, const Entry& entry) {
    std::cout << "a project folder named outside ASCII\n";
    const fs::path project = root / fs::path(u8"\u97f3\u58f0\u30d7\u30ed\u30b8\u30a7\u30af\u30c8");
    cyxwiz::SetProjectCacheRoot(project);
    const auto spec = SpecOf(entry, Mel());
    const auto made = cyxwiz::PrepareAudioSet(entry, spec);
    Check(made.set && !made.from_cache && made.set->Path().parent_path() == project / "cache" / "audio",
          "prepared in it (" + made.error + ")");
    const auto again = cyxwiz::PrepareAudioSet(entry, spec);
    Check(again.set && again.from_cache, "opened from it again");
    cyxwiz::CacheFolder folder;
    folder.path = project / "cache" / "audio";
    folder.extension = ".arrow";
    Check(cyxwiz::ClearCacheFolder(folder).in_use == 1 && fs::exists(made.set->Path()), "Clear keeps the open set");
}

// The gather of rows kept one after another: each clip's own frames from its
// start, zeros after; a start outside the set is an error, not a read.
void TestGatherPreparedRows() {
    std::cout << "the gather of rows kept one after another\n";
    std::vector<float> host(40);
    for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<float>(i + 1);
    const af::array values(static_cast<dim_t>(host.size()), host.data());
    // bins 2; clip 0 from 4 with 3 frames, clip 1 from 30 with 1, clip 2 from 0 with 4.
    const std::vector<int64_t> first{4, 30, 0};
    const std::vector<int32_t> own{3, 1, 4};
    const af::array batch = cyxwiz::GatherPreparedRows(values, first, own, 4, 2);
    std::vector<float> got(static_cast<size_t>(batch.elements()));
    batch.host(got.data());
    bool same = batch.dims(0) == 2 && batch.dims(1) == 4 && batch.dims(2) == 3;
    for (size_t c = 0; c < 3 && same; ++c)
        for (int64_t f = 0; f < 4; ++f)
            for (int64_t b = 0; b < 2; ++b) {
                const float want = f < own[c] ? host[static_cast<size_t>(first[c] + f * 2 + b)] : 0.0f;
                same = same && got[static_cast<size_t>(b + 2 * f + 8 * static_cast<int64_t>(c))] == want;
            }
    Check(same, "each clip's own frames from its start, zeros after");
    bool threw = false;
    try {
        cyxwiz::GatherPreparedRows(values, {38}, {2}, 2, 2);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    Check(threw, "a row past the end of the set is an error");

    // Fixed rows, a column each: rows 3, 0 and 3 again of four rows of
    // 2 frames x 3 bins.
    std::vector<float> fixed(24);
    for (size_t i = 0; i < fixed.size(); ++i) fixed[i] = static_cast<float>(100 + i);
    const af::array columns(6, 4, fixed.data());
    const af::array rows = cyxwiz::GatherFixedRows(columns, {3, 0, 3}, 2, 3);
    std::vector<float> taken(static_cast<size_t>(rows.elements()));
    rows.host(taken.data());
    bool exact = rows.dims(0) == 3 && rows.dims(1) == 2 && rows.dims(2) == 3;
    const size_t picked[] = {3, 0, 3};
    for (size_t c = 0; c < 3 && exact; ++c)
        exact = std::equal(taken.begin() + static_cast<std::ptrdiff_t>(c * 6), taken.begin() + static_cast<std::ptrdiff_t>(c * 6 + 6),
                           fixed.begin() + static_cast<std::ptrdiff_t>(picked[c] * 6));
    Check(exact, "fixed rows: each clip its row's column, as (bins, frames, clips)");
    threw = false;
    try {
        cyxwiz::GatherFixedRows(columns, {4}, 2, 3);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    Check(threw, "fixed rows: a row past the set is an error");
}

// A chunk of the preparation fits the device's budget: as many clips as keep
// its working memory within it, at most 256, at least one.
void TestChunkBound() {
    std::cout << "a chunk of the preparation fits the device's budget\n";
    cyxwiz::PreparedAudioSpec features;
    features.kind = cyxwiz::PreparedAudioKind::Features;
    features.sample_rate = 16000;
    features.features = Mel();
    features.features.spec.hop_length = 32;  // small hops: many frames a clip
    cyxwiz::PreparedAudioSpec waveform = features;
    waveform.kind = cyxwiz::PreparedAudioKind::Waveform;
    const uint64_t clip = cyxwiz::PreparedAudioClipWorkingBytes(16000, features);
    Check(clip > 16000 * sizeof(float) * 3 && cyxwiz::PreparedAudioClipWorkingBytes(16000, waveform) == 16000 * 12 &&
              cyxwiz::PreparedAudioClipWorkingBytes(32000, features) > clip,
          "a clip's working memory grows with its samples and its frames (" + std::to_string(clip) + " bytes a 1 s clip)");
    Check(cyxwiz::PreparedAudioChunkClips(16000, features, clip * 10) == 10 &&
              cyxwiz::PreparedAudioChunkClips(16000, features, clip * 10 + clip - 1) == 10,
          "ten clips' worth of budget: ten clips");
    Check(cyxwiz::PreparedAudioChunkClips(16000, features, 1) == 1 &&
              cyxwiz::PreparedAudioChunkClips(int64_t{16000} * 3600, features, clip) == 1,
          "a budget under one clip, or an hour-long recording: one at a time");
    Check(cyxwiz::PreparedAudioChunkClips(16000, features, uint64_t{1} << 40) == 256, "at most 256 clips");
    Check(cyxwiz::PreparedAudioChunkClips(16000, waveform, clip * 10) > 10, "whole waveforms take less than features");
}

// A run makes the set; a second run, Run Test and Local Debug read it.
void TestEveryReader(const fs::path& root) {
    std::cout << "the runs, Run Test and Local Debug read one set\n";
    cyxwiz::SetProjectCacheRoot(root / "project_readers");
    const Entry entry = WriteClips(root / "tones");
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("audio_store", entry);
    const Graph graph = AudioGraph("audio_store", {{T::Flatten, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, "per_bin");
    const auto config = Compile(graph);
    LogCapture log;
    const Trained first = Train(entry, config, root / "readers_1");
    Check(first.metrics.is_complete && log.Lines().Count("Preparing audio: ") >= 1 && log.Lines().Count("Reading the ") == 0,
          "the first run prepares the set (" + first.error + ")");
    const size_t preparing = log.Lines().Count("Preparing audio: ");
    const Trained second = Train(entry, config, root / "readers_2");
    Check(second.metrics.is_complete && log.Lines().Count("Reading the ") == 1 &&
              second.metrics.test_accuracy == first.metrics.test_accuracy,
          "a second run reads it and trains the same");

    cyxwiz::TestExecutor tester(config, cyxwiz::AudioTrainingRecipe(entry).make_test);
    tester.SetModel(second.model);
    if (second.run) tester.SetTrainedRun(*second.run);
    tester.Test(4);
    Check(tester.GetMetrics().is_complete && log.Lines().Count("Reading the ") == 2, "Run Test reads it");

    cyxwiz::TrainingConfiguration debug = config;
    cyxwiz::DebugSampleRequest request;
    request.index = 3;
    request.nodes = &graph.nodes;
    request.links = &graph.links;
    const auto sample = cyxwiz::MakeDebugSample(debug, request);
    Check(sample.ok() && log.Lines().Count("Reading the ") == 3, "Local Debug reads it (" + sample.unavailable + ")");
    Check(log.Lines().Count("Preparing audio: ") == preparing &&
              FilesIn(root / "project_readers" / "cache" / "audio", ".arrow") == 1,
          "one set file serves them all");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("audio_store");
}

}  // namespace

// The Audio Augmentation on the device (audio_augmentation.h).
void TestAugmentation(const fs::path& root, Entry entry) {
    std::cout << "the Audio Augmentation\n";
    cyxwiz::SetProjectCacheRoot(root / "project_augment");
    entry.clip_mode = cyxwiz::AudioClipMode::Head;
    constexpr uint64_t kRound = (uint64_t{0x9E3779B9u ^ 5u} << 32) | 3u;
    const auto usable = entry.manifest->UsableRows();

    // Three clips of the waveform set: the first whole, the second cut to half
    // its samples (zeros after, as a batch pads it), the third silent.
    auto source = Batcher(entry, Augmented(true, false));
    source->PrepareData();
    const cyxwiz::PreparedAudioSet& set = *source->PreparedSet();
    const auto at0 = static_cast<size_t>(set.RowOf(usable[0])), at1 = static_cast<size_t>(set.RowOf(usable[1]));
    const int32_t own0 = set.Length(at0), own1 = set.Length(at1) / 2;
    const int64_t samples = std::max<int64_t>(own0, own1);
    std::vector<float> host(static_cast<size_t>(samples) * 3, 0.0f);
    std::memcpy(host.data(), set.Values(at0), static_cast<size_t>(own0) * sizeof(float));
    std::memcpy(host.data() + samples, set.Values(at1), static_cast<size_t>(own1) * sizeof(float));
    const std::vector<int32_t> own{own0, own1, static_cast<int32_t>(samples)};
    const std::vector<int64_t> rows{static_cast<int64_t>(usable[0]), static_cast<int64_t>(usable[1]),
                                    static_cast<int64_t>(usable[2])};
    const af::array waves(samples, 3, host.data());
    const auto read = [](const af::array& a) {
        std::vector<float> out(static_cast<size_t>(a.elements()));
        a.host(out.data());
        return out;
    };

    cyxwiz::AudioAugmentationSpec noise_only;
    noise_only.gain_probability = 0.0f;
    noise_only.noise_probability = 1.0f;
    noise_only.snr_min_db = 5.0f;
    noise_only.snr_max_db = 25.0f;
    const std::vector<float> noisy = read(cyxwiz::AugmentAudioWaveforms(waves, own, rows, kRound, noise_only, 16000, {}, "test"));
    bool snr_as_drawn = true, padding_kept = true, silent_kept = true;
    for (size_t c = 0; c < 2; ++c) {
        double signal = 0.0, noise = 0.0;
        for (int64_t i = 0; i < samples; ++i) {
            const size_t at = c * static_cast<size_t>(samples) + static_cast<size_t>(i);
            if (i < own[c]) {
                signal += double(host[at]) * host[at];
                noise += (double(noisy[at]) - host[at]) * (double(noisy[at]) - host[at]);
            } else {
                padding_kept = padding_kept && noisy[at] == 0.0f;
            }
        }
        const float drawn = cyxwiz::DrawAudioWaveform(noise_only, kRound, rows[c]).snr_db;
        const double measured = 10.0 * std::log10(signal / noise);
        std::printf("  clip %zu: SNR %.4f dB measured, %.4f dB drawn\n", c, measured, drawn);
        snr_as_drawn = snr_as_drawn && drawn >= 5.0f && drawn <= 25.0f && std::fabs(measured - drawn) < 0.5;
    }
    for (int64_t i = 0; i < samples; ++i) silent_kept = silent_kept && noisy[2 * static_cast<size_t>(samples) + i] == 0.0f;
    Check(snr_as_drawn, "the noise gives each clip the SNR drawn for it (within 0.5 dB, over its own samples)");
    Check(padding_kept, "the noise leaves the samples after a clip's own as 0");
    Check(silent_kept, "a silent clip is left silent");

    cyxwiz::AudioAugmentationSpec gain_only;
    gain_only.gain_probability = 1.0f;
    gain_only.noise_probability = 0.0f;
    const std::vector<float> gained = read(cyxwiz::AugmentAudioWaveforms(waves, own, rows, kRound, gain_only, 16000, {}, "test"));
    bool gain_as_drawn = true;
    for (size_t c = 0; c < 2; ++c) {
        const float g = cyxwiz::DrawAudioWaveform(gain_only, kRound, rows[c]).gain_db;
        const double factor = std::pow(10.0, g / 20.0);
        for (int64_t i = 0; i < own[c]; ++i) {
            const size_t at = c * static_cast<size_t>(samples) + static_cast<size_t>(i);
            gain_as_drawn = gain_as_drawn && g >= -6.0f && g <= 6.0f &&
                            std::fabs(gained[at] - host[at] * factor) <= 1e-6 * (1.0 + std::fabs(host[at] * factor));
        }
    }
    Check(gain_as_drawn, "the gain multiplies each clip by 10^(g / 20) with the g drawn for it");

    // The draws are the clip's, not its place's: the batch in the other
    // order gives each clip the same values.
    cyxwiz::AudioAugmentationSpec both = noise_only;
    both.gain_probability = 1.0f;
    const af::array swapped = af::join(1, waves.col(1), waves.col(0));
    const std::vector<float> forward =
        read(cyxwiz::AugmentAudioWaveforms(waves(af::span, af::seq(0, 1)), {own0, own1}, {rows[0], rows[1]}, kRound, both, 16000, {}, "test"));
    const std::vector<float> backward =
        read(cyxwiz::AugmentAudioWaveforms(swapped, {own1, own0}, {rows[1], rows[0]}, kRound, both, 16000, {}, "test"));
    double worst = 0.0;
    for (int64_t i = 0; i < samples; ++i) {
        worst = std::max(worst, double(std::fabs(forward[i] - backward[samples + i])));
        worst = std::max(worst, double(std::fabs(forward[samples + i] - backward[i])));
    }
    Check(worst <= 1e-6, "a clip's gain and noise do not depend on its place in the batch (" + std::to_string(worst) + ")");
    const std::vector<float> other_epoch =
        read(cyxwiz::AugmentAudioWaveforms(waves(af::span, af::seq(0, 1)), {own0, own1}, {rows[0], rows[1]}, kRound + 1,
                                           both, 16000, {}, "test"));
    Check(other_epoch != forward, "another epoch draws other gain and noise");

    // Masks: features of ones, (bins, frames, clips); the second and third
    // clips own fewer frames than the batch.
    constexpr int64_t kBins = 40, kMaskFrames = 30;
    const std::vector<int32_t> own_frames{30, 12, 1};
    cyxwiz::AudioAugmentationSpec masks;
    masks.gain_probability = masks.noise_probability = 0.0f;
    masks.freq_mask_probability = masks.time_mask_probability = 1.0f;
    masks.freq_masks = 2;
    masks.freq_mask_bins = 10;
    masks.time_masks = 2;
    masks.time_mask_frames = 50;  // wider than every clip: a clip's own frames bound it
    const std::vector<float> masked = read(cyxwiz::MaskAudioFeatures(af::constant(1.0f, kBins, kMaskFrames, 3), own_frames,
                                                                     rows, kRound, masks, 1, 0, "test"));
    bool exact = true, inside = true;
    size_t zeros = 0;
    for (size_t c = 0; c < 3; ++c) {
        const cyxwiz::AudioMaskDraws draws = cyxwiz::DrawAudioMasks(masks, kRound, rows[c], kBins, own_frames[c]);
        for (const auto& [first, end] : draws.frames) inside = inside && first >= 0 && end <= own_frames[c];
        for (int64_t f = 0; f < kMaskFrames; ++f)
            for (int64_t bin = 0; bin < kBins; ++bin) {
                bool in_bins = false, in_frames = false;
                for (const auto& [first, end] : draws.bins) in_bins = in_bins || (bin >= first && bin < end);
                for (const auto& [first, end] : draws.frames) in_frames = in_frames || (f >= first && f < end);
                const float value = masked[(c * kMaskFrames + f) * kBins + bin];
                exact = exact && value == (in_bins || in_frames ? 0.0f : 1.0f);
                // A frequency mask spans every frame, padding included; a time
                // mask never reaches the padding.
                if (f >= own_frames[c] && !in_bins) inside = inside && value == 1.0f;
                zeros += value == 0.0f;
            }
    }
    Check(exact && zeros > 0, "the masks set exactly the drawn bins and frames to 0 (" + std::to_string(zeros) + " values)");
    Check(inside, "a time mask stays inside the clip's own frames");
    {
        // The spans themselves, without DrawAudioMasks' own span code: for
        // 300 rows (own frames 1 to 60, wider and narrower than the
        // settings), each mask is torchaudio's span of the documented
        // uniforms of the clip's key (frequency mask m: 16 + 2m, 17 + 2m;
        // time mask m: 1024 + 2m, 1025 + 2m) for a width up to min(setting,
        // axis), and lies inside the axis (the bins; the clip's own frames).
        cyxwiz::AudioAugmentationSpec wide = masks;
        wide.freq_masks = wide.time_masks = 3;
        wide.time_mask_frames = 25;
        bool torchaudio_spans = true, inside_axis = true;
        size_t spans = 0;
        for (int64_t row = 0; row < 300; ++row) {
            const int64_t own_frames_of_row = 1 + row % 60;
            const uint64_t key = cyxwiz::AudioAugmentationKey(kRound, row);
            const auto expected = [&](uint64_t first_index, int count, int setting, int64_t size) {
                std::vector<std::pair<int64_t, int64_t>> out;
                const int widest = static_cast<int>(std::min<int64_t>(setting, size));
                for (int m = 0; m < count; ++m) {
                    const uint64_t at = first_index + 2 * static_cast<uint64_t>(m);
                    const float u_width = cyxwiz::audio::CounterUniform(key, at);
                    const float u_start = cyxwiz::audio::CounterUniform(key, at + 1);
                    // mask_along_axis_iid in float32: value = u * param,
                    // min_value = u * (size - value), first = long(min_value),
                    // end = first + long(value).
                    const float width = u_width * static_cast<float>(widest);
                    const float low = u_start * (static_cast<float>(size) - width);
                    const auto first = static_cast<int64_t>(low);
                    const int64_t end = first + static_cast<int64_t>(width);
                    if (end > first) out.emplace_back(first, end);
                }
                return out;
            };
            const cyxwiz::AudioMaskDraws draws = cyxwiz::DrawAudioMasks(wide, kRound, row, kBins, own_frames_of_row);
            torchaudio_spans = torchaudio_spans && draws.bins == expected(16, wide.freq_masks, wide.freq_mask_bins, kBins) &&
                               draws.frames == expected(1024, wide.time_masks, wide.time_mask_frames, own_frames_of_row);
            for (const auto& [first, end] : draws.bins)
                inside_axis = inside_axis && first >= 0 && end <= kBins && end - first <= wide.freq_mask_bins;
            for (const auto& [first, end] : draws.frames)
                inside_axis = inside_axis && first >= 0 && end <= own_frames_of_row && end - first <= std::min<int64_t>(wide.time_mask_frames, own_frames_of_row);
            spans += draws.bins.size() + draws.frames.size();
        }
        Check(torchaudio_spans && spans > 600, "each mask is torchaudio's span of the clip's documented uniforms (300 rows, " +
                                                   std::to_string(spans) + " masks)");
        Check(inside_axis, "every mask lies inside its axis and is at most min(its setting, the axis) wide");
    }

    // Masks alone keep the features set: a run with them decodes nothing after
    // a run without, and its Train batches differ.
    auto plain = Batcher(entry, Mel());
    const std::vector<float> plain_pass = Pass(*plain);
    auto masked_run = Batcher(entry, Augmented(false, true));
    const std::vector<float> masked_pass = Pass(*masked_run);
    Check(masked_run->PreparedSet() && masked_run->PreparedSet()->Kind() == cyxwiz::PreparedAudioKind::Features &&
              masked_run->DecodedRecordings() == 0,
          "masks alone read the features set made without them (" + std::to_string(masked_run->DecodedRecordings()) +
              " decoded)");
    Check(masked_pass.size() == plain_pass.size() && masked_pass != plain_pass, "masks change the Train batches");
}

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_prepared_audio_set")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_prepared_audio_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        TestChunkBound();
        TestGatherPreparedRows();
        const Entry entry = WriteSet(root / "set", 23);
        TestStoreIsTheClips(root, entry);
        TestAugmentation(root, entry);
        TestWaveformInput(root, entry);
        TestCentreAtAnotherRate(root);
        TestThreads(root, entry);
        TestOverBudget(root, entry);
        TestDamagedFile(root, entry);
        TestTwoAtOnce(root, entry);
        TestProjectSwitch(root, entry);
        TestFolderNamedOutsideAscii(root, entry);
        TestTouchedFile(root, WriteSet(root / "touch", 9));
        TestSecondRunDecodesNothing(root, WriteSet(root / "again", 9));
        TestStop(root);
        TestEveryReader(root);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot("");
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
