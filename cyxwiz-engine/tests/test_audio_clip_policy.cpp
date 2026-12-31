// The clip policy of an audio Data Input: which samples of each recording a
// batch reads (head, centre, random for Train with the centre for Validation
// and Test, or the whole recording), each clip's features computed as if it
// were alone, each clip's own frames carried with the batch to the layers that
// read lengths, a Random window drawn from the epoch's seed and the row alone
// (so a resumed run replays it, and SkipBatches passes batches by place
// without reading a clip), what a whole-clip graph may put
// after the features, and the clip mode recorded by name with the checkpoint.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/model_builder.h"
#include "../src/core/sequence_length_readers.h"
#include "../src/core/sequence_pool_layers.h"
#include <cyxwiz/error_codes.h>
#include <cyxwiz/sequence_lengths.h>
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <limits>
#include <vector>

#include <arrayfire.h>
#include <nlohmann/json.hpp>

using namespace cyxwiz::test::audio_graph;
using cyxwiz::AudioClipMode;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

bool Same(const cyxwiz::AudioClipWindow& a, int64_t first, int64_t samples) {
    return a.first == first && a.samples == samples;
}

void TestClipBounds() {
    Entry entry;
    entry.target_sr = 8000;
    entry.max_duration = 0.25f;
    entry.clip_mode = AudioClipMode::Whole;
    const auto fallback = cyxwiz::AudioSetClipBounds(entry);
    Check(fallback.samples == 2000 && !fallback.shortest, "before loading, use the configured cap");

    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    entry.manifest = manifest;
    const auto empty = cyxwiz::AudioSetClipBounds(entry);
    Check(empty.samples == 1 && !empty.shortest, "an empty manifest has no shortest recording");
    const auto add = [&](int64_t frames, int rate, bool usable) {
        auto& row = manifest->rows.emplace_back();
        row.frames = frames;
        row.sample_rate = rate;
        if (!usable) row.unusable = "excluded";
    };
    add(1, 8000, false);
    add(0, 8000, true);
    add(1200, 8000, true);
    add(1600, 16000, true);
    add(4000, 4000, true);
    add(30000, 8000, false);
    const auto whole = cyxwiz::AudioSetClipBounds(entry);
    Check(whole.shortest == 800 && whole.samples == 8000, "both extremes use usable rows at the target rate");
    for (auto mode : {AudioClipMode::Head, AudioClipMode::Centre, AudioClipMode::Random}) {
        entry.clip_mode = mode;
        const auto fixed = cyxwiz::AudioSetClipBounds(entry);
        Check(fixed.samples == 2000 && !fixed.shortest, "fixed windows use only the cap");
    }
}

void TestWindows() {
    std::cout << "the window of each mode\n";
    using cyxwiz::AudioClipWindowOf;
    Check(Same(AudioClipWindowOf(AudioClipMode::Head, 1000, 400, true, 1, 3), 0, 400), "head: from the start");
    Check(Same(AudioClipWindowOf(AudioClipMode::Centre, 1000, 400, true, 1, 3), 300, 400), "centre: around the middle");
    Check(Same(AudioClipWindowOf(AudioClipMode::Random, 1000, 400, false, 1, 3), 300, 400),
          "random: Validation and Test take the centre");
    Check(Same(AudioClipWindowOf(AudioClipMode::Whole, 1000, 400, true, 1, 3), 0, 1000), "whole: the whole recording");
    for (const auto mode : {AudioClipMode::Head, AudioClipMode::Centre, AudioClipMode::Random, AudioClipMode::Whole})
        Check(Same(AudioClipWindowOf(mode, 300, 400, true, 9, 3), 0, 300),
              std::string(cyxwiz::AudioClipModeWord(mode)) + ": a recording shorter than the cap is read whole");

    std::set<int64_t> by_seed, by_row;
    bool inside = true, again = true;
    for (uint64_t seed = 0; seed < 32; ++seed) {
        const auto w = AudioClipWindowOf(AudioClipMode::Random, 1000, 400, true, seed, 5);
        inside = inside && w.first >= 0 && w.first <= 600 && w.samples == 400;
        again = again && Same(AudioClipWindowOf(AudioClipMode::Random, 1000, 400, true, seed, 5), w.first, w.samples);
        by_seed.insert(w.first);
        by_row.insert(AudioClipWindowOf(AudioClipMode::Random, 1000, 400, true, 77, static_cast<int64_t>(seed)).first);
    }
    Check(inside, "random: every window lies inside the recording");
    Check(again, "random: the same seed and row draw the same window");
    Check(by_seed.size() > 16 && by_row.size() > 16, "random: another epoch or another row draws another place (" +
                                                         std::to_string(by_seed.size()) + " and " +
                                                         std::to_string(by_row.size()) + " places of 32)");
    std::string words;
    AudioClipMode read = AudioClipMode::Head;
    for (const char* word : cyxwiz::kAudioClipModeWords)
        words += cyxwiz::ReadAudioClipMode(word, read) && std::string(cyxwiz::AudioClipModeWord(read)) == word ? "" : word;
    Check(words.empty() && !cyxwiz::ReadAudioClipMode("middle", read), "the words read back, another word is refused");
}

// Clips at 8 kHz in two classes: a 1 s tone of each, and recordings of 0.15 s to
// 0.6 s. The length cap is 0.25 s.
Entry WriteVaried(const fs::path& folder, AudioClipMode mode) {
    for (size_t i = 0; i < 12; ++i) {
        const size_t samples = 1200 + 300 * i;
        cyxwiz::test::WriteAudio(folder / (i % 2 ? "high" : "low") / ("v" + std::to_string(i) + ".wav"),
                                 cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(samples, (i % 2 ? 1800.0 : 400.0) + 15.0 * i, kRate,
                                                    0.1 + 0.05 * static_cast<double>(i)));
    }
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = kSeconds;
    entry.clip_mode = mode;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

std::vector<float> Values(const cyxwiz::Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

std::vector<int32_t> Lengths(const cyxwiz::Batch& b) {
    if (!b.HasLengths()) return {};
    const int32_t* data = b.lengths.ReadData<int32_t>();
    return std::vector<int32_t>(data, data + b.lengths.NumElements());
}

struct Pass {
    std::vector<std::vector<float>> data;
    std::vector<std::vector<int64_t>> rows;
    std::vector<std::vector<int32_t>> lengths;
    std::map<int64_t, std::vector<float>> clips;  // row id -> its features
    bool operator==(const Pass& o) const { return data == o.data && rows == o.rows && lengths == o.lengths; }
};

Pass Drain(cyxwiz::IBatcher& batcher) {
    Pass pass;
    while (!batcher.IsEpochComplete()) {
        const cyxwiz::Batch b = batcher.GetNextBatch();
        if (b.size == 0) break;
        pass.data.push_back(Values(b.data));
        const size_t per_clip = pass.data.back().size() / b.size;
        for (size_t i = 0; i < b.size; ++i)
            pass.clips[b.row_ids[i]].assign(pass.data.back().begin() + static_cast<std::ptrdiff_t>(i * per_clip),
                                            pass.data.back().begin() + static_cast<std::ptrdiff_t>((i + 1) * per_clip));
        pass.rows.push_back(b.row_ids);
        pass.lengths.push_back(Lengths(b));
    }
    return pass;
}

// `augment`: with the Audio Augmentation's gain, noise and masks at their
// defaults (each drawn per clip and epoch).
std::shared_ptr<cyxwiz::AudioDatasetBatcher> Batcher(const Entry& entry, const std::string& name, bool augment = false) {
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset(name, entry);
    auto config = Compile(AudioGraph(name, {{T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, {{"units", "2"}}}}));
    if (!config.is_valid) throw std::runtime_error("the graph on '" + name + "' does not compile: " + ErrorsOf(config));
    config.audio_preprocessing.has_augmentation = augment;
    return cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
}

// The same floats, bit for bit (not only equal as numbers: -0 and 0 differ).
bool SameBits(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0)
            return false;
    return true;
}

// A run resumed inside an epoch skips the batches its checkpoint had read: the
// cursor moves past them and no clip is read, whatever the clip mode. A
// Random window and the Audio Augmentation draw from the epoch's round and
// the row alone, so the rest of the epoch is the straight run's, bit for bit.
void TestSkipBatches(const fs::path& root) {
    std::cout << "a resumed epoch: passed by place, the rest as the straight run\n";
    struct Case {
        const char* name;
        AudioClipMode mode;
        bool augment;
    };
    for (const Case& c : {Case{"skip_head", AudioClipMode::Head, false}, Case{"skip_whole", AudioClipMode::Whole, false},
                          Case{"skip_random", AudioClipMode::Random, false},
                          Case{"skip_augmented", AudioClipMode::Head, true}}) {
        const Entry entry = WriteVaried(root / c.name, c.mode);
        auto straight = Batcher(entry, c.name, c.augment);
        straight->SetPhase(cyxwiz::BatcherPhase::Train);
        straight->BeginEpoch(11);
        const Pass all = Drain(*straight);
        auto resumed = Batcher(entry, c.name, c.augment);
        resumed->SetPhase(cyxwiz::BatcherPhase::Train);
        resumed->BeginEpoch(11);
        resumed->SkipBatches(1);
        const bool read = resumed->PreparedSet() != nullptr;
        const Pass rest = Drain(*resumed);
        const std::string name = c.name;
        Check(!read, name + ": the skipped batch is passed by place, no clip read");
        const std::vector<std::vector<float>> tail(all.data.begin() + (all.data.empty() ? 0 : 1), all.data.end());
        Check(all.data.size() > 1 && SameBits(rest.data, tail) &&
                  std::equal(rest.rows.begin(), rest.rows.end(), all.rows.begin() + 1) &&
                  std::equal(rest.lengths.begin(), rest.lengths.end(), all.lengths.begin() + 1),
              name + ": the rest of the epoch is the straight run's, bit for bit");
        // Past the end: the pass is over.
        auto over = Batcher(entry, c.name, c.augment);
        over->SetPhase(cyxwiz::BatcherPhase::Train);
        over->BeginEpoch(11);
        over->SkipBatches(all.data.size() + 3);
        Check(over->IsEpochComplete() && over->GetNextBatch().size == 0, name + ": a skip past the end ends the pass");
        over->BeginEpoch(11);
        over->SkipBatches(std::numeric_limits<size_t>::max() / 4 + 1);
        Check(over->IsEpochComplete() && !over->PreparedSet(), name + ": skip count cannot wrap or read a clip");
    }
    // A Validation pass (the centre of a Random set) is skipped the same way.
    const Entry entry = WriteVaried(root / "skip_random_val", AudioClipMode::Random);
    auto straight = Batcher(entry, "skip_random_val");
    straight->SetPhase(cyxwiz::BatcherPhase::Val);
    straight->Reset();
    const Pass all = Drain(*straight);
    auto resumed = Batcher(entry, "skip_random_val");
    resumed->SetPhase(cyxwiz::BatcherPhase::Val);
    resumed->Reset();
    resumed->SkipBatches(1);
    const bool read = resumed->PreparedSet() != nullptr;
    const Pass rest = Drain(*resumed);
    const std::vector<std::vector<float>> tail(all.data.begin() + (all.data.empty() ? 0 : 1), all.data.end());
    Check(!all.data.empty() && !read && SameBits(rest.data, tail),
          "a Validation pass of a Random set: passed by place, the rest as the straight pass");
}

void TestRandomReplays(const fs::path& root) {
    std::cout << "a random window: drawn again each epoch, replayed on resume\n";
    const Entry entry = WriteVaried(root / "random", AudioClipMode::Random);
    auto batcher = Batcher(entry, "clip_random");
    batcher->SetPhase(cyxwiz::BatcherPhase::Train);
    batcher->BeginEpoch(11);
    const Pass first = Drain(*batcher);
    batcher->BeginEpoch(12);
    const Pass second = Drain(*batcher);
    batcher->BeginEpoch(11);
    const Pass replay = Drain(*batcher);
    Check(!first.data.empty() && first == replay, "the same epoch seed gives the same batches, value for value");
    // Each row in the two epochs: a recording longer than the cap is read
    // at another place, a shorter one whole both times.
    size_t moved = 0, longer = 0, kept = 0, shorter = 0;
    for (const auto& [row, values] : first.clips) {
        const bool is_longer = cyxwiz::RecordingSamples(entry.manifest->rows[static_cast<size_t>(row)], kRate) >
                               cyxwiz::AudioClipSamples(kRate, kSeconds);
        const auto other = second.clips.find(row);
        const bool same = other != second.clips.end() && other->second == values;
        (is_longer ? longer : shorter) += 1;
        if (is_longer && !same) ++moved;
        if (!is_longer && same) ++kept;
    }
    Check(longer > 0 && moved == longer && kept == shorter && first.clips.size() == second.clips.size(),
          "another epoch reads each longer recording at another place (" + std::to_string(moved) + " of " +
              std::to_string(longer) + "), a shorter one whole (" + std::to_string(kept) + " of " +
              std::to_string(shorter) + ")");
    batcher->BeginEpoch(11);
    batcher->SkipBatches(1);
    const Pass resumed = Drain(*batcher);
    Check(resumed.data.size() + 1 == first.data.size() &&
              std::equal(resumed.data.begin(), resumed.data.end(), first.data.begin() + 1) &&
              std::equal(resumed.rows.begin(), resumed.rows.end(), first.rows.begin() + 1),
          "a run resumed after one batch reads the rest of the epoch as the straight run did");

    // Validation reads the centre, the same each pass, as a Centre set does.
    const Entry centre_entry = WriteVaried(root / "centre", AudioClipMode::Centre);
    auto centre = Batcher(centre_entry, "clip_centre");
    for (auto* b : {static_cast<cyxwiz::IBatcher*>(batcher.get()), static_cast<cyxwiz::IBatcher*>(centre.get())}) {
        b->SetPhase(cyxwiz::BatcherPhase::Val);
        b->Reset();
    }
    const Pass val = Drain(*batcher);
    batcher->Reset();
    const Pass val_again = Drain(*batcher);
    const Pass val_centre = Drain(*centre);
    Check(!val.data.empty() && val == val_again && val == val_centre,
          "Validation takes each recording's centre, the same every pass");
    const auto frames = static_cast<int32_t>(batcher->FeatureShape().frames);
    bool capped = true;
    for (const auto& lengths : first.lengths)
        for (const int32_t n : lengths) capped = capped && n >= 1 && n <= frames;
    Check(capped && !first.lengths.empty() && first.lengths.front().size() == 4,
          "every batch carries each clip's own frames, at most the cap's " + std::to_string(frames));
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_random");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_centre");
}

void TestWholeBatches(const fs::path& root) {
    std::cout << "whole clips: each batch as long as its longest clip\n";
    const Entry entry = WriteVaried(root / "whole", AudioClipMode::Whole);
    auto batcher = Batcher(entry, "clip_whole");
    Check(cyxwiz::AudioSetClipSamples(entry) == 1200 + 300 * 11, "the set's clip length is its longest recording");
    const auto spec = cyxwiz::AudioFeatureSpecOf(Compile(AudioGraph("clip_whole", {{T::LSTM, {{"hidden_size", "8"}}},
                                                                                   {T::Dense, {{"units", "2"}}}}))
                                                     .audio_preprocessing,
                                                 kRate);
    bool right = true;
    std::string seen;
    for (const auto phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher->SetPhase(phase);
        batcher->Reset();
        while (!batcher->IsEpochComplete()) {
            const cyxwiz::Batch b = batcher->GetNextBatch();
            const auto lengths = Lengths(b);
            int32_t longest = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                const auto& row = entry.manifest->rows[static_cast<size_t>(b.row_ids[i])];
                right = right && lengths[i] == static_cast<int32_t>(cyxwiz::audio::FrameCount(spec, row.frames));
                longest = std::max(longest, lengths[i]);
            }
            right = right && !lengths.empty() && b.data.Shape()[1] == static_cast<size_t>(longest);
            seen += std::to_string(b.data.Shape()[1]) + " ";
        }
    }
    Check(right, "a batch's frames are its longest clip's, and each clip's frames are its whole recording's (" + seen + ")");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_whole");
}

// A clip's features are its own: the same alone, padded into a 1 s or a 5 s
// window, and beside a louder batchmate; the frames after its own are 0.
void TestFeaturesAreTheClips() {
    std::cout << "a clip's features do not depend on its window or its batch\n";
    const std::vector<float> clip = cyxwiz::test::Tone(kRate, 700.0, kRate, 0.2);  // 1 s
    const std::vector<float> loud = cyxwiz::test::Tone(5 * kRate, 1300.0, kRate, 0.9);
    for (const auto type : {T::Spectrogram, T::MelSpectrogram, T::MFCC}) {
        const auto config = Compile(AudioGraph("clip_features", {{T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, kScores}},
                                               type == T::MFCC ? Params{{"n_mfcc", "8"}} : Params{}, type));
        if (!config.is_valid) {
            Check(false, "compiles: " + ErrorsOf(config));
            continue;
        }
        const auto& audio = config.audio_preprocessing;
        std::vector<int32_t> alone_frames, padded_frames;
        const af::array alone = cyxwiz::ComputeAudioFeatures(cyxwiz::Tensor({1, clip.size()}, clip.data()),
                                                             {static_cast<int32_t>(clip.size())}, kRate, audio, alone_frames);
        std::vector<float> wide(2 * loud.size(), 0.0f);
        std::copy(clip.begin(), clip.end(), wide.begin());
        std::copy(loud.begin(), loud.end(), wide.begin() + static_cast<std::ptrdiff_t>(loud.size()));
        const af::array padded = cyxwiz::ComputeAudioFeatures(
            cyxwiz::Tensor({2, loud.size()}, wide.data()),
            {static_cast<int32_t>(clip.size()), static_cast<int32_t>(loud.size())}, kRate, audio, padded_frames);
        const dim_t bins = alone.dims(0), own = alone.dims(1), frames = padded.dims(1);
        std::vector<float> a(static_cast<size_t>(alone.elements())), p(static_cast<size_t>(padded.elements()));
        alone.host(a.data());
        padded.host(p.data());
        double worst = 0.0, largest = 0.0, after = 0.0;
        for (dim_t f = 0; f < frames; ++f)
            for (dim_t b = 0; b < bins; ++b) {
                const float v = p[static_cast<size_t>(f * bins + b)];
                if (f < own) {
                    worst = std::max(worst, std::fabs(static_cast<double>(v) - a[static_cast<size_t>(f * bins + b)]));
                    largest = std::max(largest, std::fabs(static_cast<double>(a[static_cast<size_t>(f * bins + b)])));
                } else {
                    after = std::max(after, std::fabs(static_cast<double>(v)));
                }
            }
        const std::string name = type == T::Spectrogram ? "Spectrogram" : type == T::MFCC ? "MFCC" : "Mel Spectrogram";
        std::printf("    %-16s %lld own frames of %lld, error %.2e, after them %.2e\n", name.c_str(),
                    static_cast<long long>(own), static_cast<long long>(frames), largest > 0 ? worst / largest : worst, after);
        Check(padded_frames == std::vector<int32_t>({static_cast<int32_t>(own), static_cast<int32_t>(frames)}) &&
                  worst <= 1e-5 * std::max(1.0, largest) && after == 0.0,
              name + ": a 1 s clip's frames are the same alone and in a 5 s window beside a louder clip, and 0 after");
    }
}

void TestWholeCompile(const fs::path& root) {
    std::cout << "what a whole-clip graph may put after the features\n";
    const Entry entry = WriteVaried(root / "whole_graphs", AudioClipMode::Whole);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_whole_graphs", entry);
    const auto issues = [](const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level) {
        std::string text;
        for (const auto& issue : config.issues)
            if (issue.level == level && Has(issue.message, "Whole clip")) text += "[" + issue.node_name + "] " + issue.message + " ";
        return text;
    };
    const Params two = {{"units", "2"}};
    const auto lstm = Compile(AudioGraph("clip_whole_graphs", {{T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, two}}));
    Check(lstm.is_valid && issues(lstm, cyxwiz::IssueLevel::Warning).empty() &&
              lstm.audio_preprocessing.clip_mode == AudioClipMode::Whole &&
              lstm.audio_preprocessing.clip_samples == cyxwiz::AudioSetClipSamples(entry),
          "LSTM -> Dense compiles, its samples as long as the longest recording (" + ErrorsOf(lstm) + ")");
    const auto reads = cyxwiz::LayersReadingSequenceLengths(lstm);
    Check(!reads.empty() && reads.front(), "the LSTM reads each clip's frames");
    const auto stacked = Compile(AudioGraph("clip_whole_graphs", {{T::LayerNorm, {}},
                                                                  {T::GRU, {{"hidden_size", "8"}, {"return_sequences", "true"}}},
                                                                  {T::LSTM, {{"hidden_size", "8"}}},
                                                                  {T::Dense, two}}));
    Check(stacked.is_valid, "Layer Norm -> GRU (every step) -> LSTM -> Dense compiles (" + ErrorsOf(stacked) + ")");
    const auto flat = Compile(AudioGraph("clip_whole_graphs", {{T::Flatten, {}}, {T::Dense, two}}));
    Check(!flat.is_valid && Has(issues(flat, cyxwiz::IssueLevel::Error), "[Layer 1]"),
          "Flatten after whole clips is refused, naming it: " + issues(flat, cyxwiz::IssueLevel::Error));
    // Conv1D reads each clip's own frames (TOFIX251 251.10b): no warning, and
    // the Conv1D and the pool closing its section both read the lengths.
    // Fail-first: it warned that Conv1D read the padding as silence.
    const auto pooled = Compile(AudioGraph("clip_whole_graphs", {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "3"}}},
                                                                 {T::GlobalAvgPool, {}}, {T::Dense, two}}));
    const auto pooled_reads = cyxwiz::LayersReadingSequenceLengths(pooled);
    Check(pooled.is_valid && issues(pooled, cyxwiz::IssueLevel::Warning).empty() && pooled_reads.size() == 3 &&
              pooled_reads[0] && pooled_reads[1] && !pooled_reads[2],
          "a Conv1D after whole clips compiles with no warning, it and its closing pool reading each clip's frames" +
              issues(pooled, cyxwiz::IssueLevel::Warning));
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_whole_graphs");

    Check(!cyxwiz::SequenceLengthsPadId(lstm), "no pad id stands for the clips' lengths: they come with the batch");
    // With a length cap every clip has the cap's frames: a shorter recording
    // is padded with silence, and the layers read it as the export does.
    const auto head = Compile(AudioGraph("audio_clip_policy", {{T::LSTM, {{"hidden_size", "8"}}}, {T::Dense, kScores}}));
    const auto head_reads = cyxwiz::LayersReadingSequenceLengths(head);
    Check(head.is_valid && !head_reads.empty() && !head_reads.front(),
          "with a length cap the LSTM reads every frame of the cap");
}

// The raw waveform (TOFIX251 251.10d): with no feature node the model reads
// [samples, 1] per clip; a strided Conv1D opens it, Whole clip carries each
// clip's samples, and what cannot read a waveform is refused by name.
void TestWaveformCompile(const fs::path& root) {
    std::cout << "the raw waveform\n";
    const Entry entry = WriteVaried(root / "waveform_graphs", AudioClipMode::Whole);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_waveform", entry);
    const auto of_level = [](const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level) {
        std::string text;
        for (const auto& issue : config.issues)
            if (issue.level == level) text += "[" + issue.node_name + "] " + issue.message + " ";
        return text;
    };
    const Params two = {{"units", "2"}};
    const Layers m5 = {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "80"}, {"stride", "16"}, {"padding", "valid"}}},
                       {T::ReLU, {}},
                       {T::GlobalAvgPool, {}},
                       {T::Dense, two}};
    const size_t longest = static_cast<size_t>(cyxwiz::AudioSetClipSamples(entry));
    const auto conv = Compile(WaveformGraph("clip_waveform", m5));
    const auto reads = cyxwiz::LayersReadingSequenceLengths(conv);
    Check(conv.is_valid && conv.input_shape == std::vector<size_t>{longest, 1} &&
              !conv.audio_preprocessing.has_feature_node && reads.size() == 4 && reads[0] && reads[2] &&
              !conv.layers.empty() && conv.layers[0].output_shape == std::vector<size_t>{(longest - 80) / 16 + 1, 4},
          "a strided Conv1D on the raw waveform compiles, [" + std::to_string(longest) +
              " samples, 1], it and its closing pool reading each clip's samples: " + ErrorsOf(conv));
    Check(Has(of_level(conv, cyxwiz::IssueLevel::Info), "[Data Input] 'Data Input' gives the model the raw waveform") &&
              of_level(conv, cyxwiz::IssueLevel::Warning).empty(),
          "an Info on the Data Input says it, no warning: " + of_level(conv, cyxwiz::IssueLevel::Info));
    const auto dense = Compile(WaveformGraph("clip_waveform", {{T::Dense, two}}));
    bool on_input = false;
    for (const auto& issue : dense.issues)
        on_input = on_input || (issue.level == cyxwiz::IssueLevel::Error && issue.node_name == "Data Input" &&
                                issue.error_code == cyxwiz::errors::Compiler::AudioFeaturesMissing && Has(issue.message, "'Layer 1'"));
    Check(!dense.is_valid && on_input,
          "a Dense first on the raw waveform is refused on the Data Input with CW-C-0205 (its quick fix adds a "
          "feature node there): " + ErrorsOf(dense));
    const auto norm = Compile(WaveformGraph("clip_waveform", {{T::BatchNorm, {}}, {T::Dense, two}}));
    Check(!norm.is_valid && Has(ErrorsOf(norm), "[Data Input] 'Layer 1' reads one row of values per clip"),
          "and a Batch Norm first: " + ErrorsOf(norm));
    const auto flat = Compile(WaveformGraph("clip_waveform", {{T::Flatten, {}}, {T::Dense, two}}));
    Check(!flat.is_valid && Has(ErrorsOf(flat), "same number of samples") && !Has(ErrorsOf(flat), "frames"),
          "Flatten on whole waveforms is refused in samples: " + ErrorsOf(flat));
    const auto masked = Compile(WaveformGraph("clip_waveform", m5, {{T::AudioAugmentation, {}}}));
    Check(!masked.is_valid && Has(ErrorsOf(masked), cyxwiz::kAudioMasksNeedFeaturesMessage),
          "masks on the raw waveform are refused, saying what to do: " + ErrorsOf(masked));
    const auto gain = Compile(WaveformGraph("clip_waveform", m5,
                                            {{T::AudioAugmentation, {{"freq_mask_probability", "0"},
                                                                     {"time_mask_probability", "0"}}}}));
    Check(gain.is_valid, "gain and noise on the raw waveform compile: " + ErrorsOf(gain));
    const auto per_bin = Compile(WaveformGraph("clip_waveform", m5, {{T::Normalize, {{"statistics", "per_bin"}}}}));
    Check(!per_bin.is_valid && Has(ErrorsOf(per_bin), "Per bin scales each feature row") &&
              Has(ErrorsOf(per_bin), "use Per clip"),
          "Per bin on the raw waveform is refused by name: " + ErrorsOf(per_bin));
    const auto per_clip = Compile(WaveformGraph("clip_waveform", m5, {{T::Normalize, {{"statistics", "per_clip"}}}}));
    Check(per_clip.is_valid && per_clip.preprocessing.norm_statistics == "per_clip",
          "Per clip on the raw waveform compiles: " + ErrorsOf(per_clip));
    const auto channel = Compile(WaveformGraph("clip_waveform", m5, {{T::Normalize, {{"statistics", "per_channel"}}}}));
    Check(!channel.is_valid && Has(ErrorsOf(channel), "Use Per clip or Same"),
          "Per channel on the raw waveform is refused: " + ErrorsOf(channel));
    // An LSTM straight on the waveform: its steps are the clips' samples, so
    // the memory estimate (from the input shape and the layers' shapes) sees them.
    const auto lstm = Compile(WaveformGraph("clip_waveform", {{T::LSTM, {{"hidden_size", "4"},
                                                                         {"return_sequences", "true"}}},
                                                              {T::GlobalAvgPool, {}}, {T::Dense, two}}));
    Check(lstm.is_valid && lstm.input_shape == std::vector<size_t>{longest, 1} && !lstm.layers.empty() &&
              lstm.layers[0].output_shape == std::vector<size_t>{longest, 4},
          "an LSTM on the raw waveform runs over every sample: " + ErrorsOf(lstm));
    // And it trains: whole waveforms, each scaled by its own samples (Per
    // clip), through the strided Conv1D, each clip's own samples, to a finite
    // loss.
    auto train = per_clip;
    train.epochs = 3;
    const Trained trained = per_clip.is_valid ? Train(entry, train, root / "waveform_run") : Trained{};
    bool finite = !trained.metrics.loss_history.empty();
    for (const float loss : trained.metrics.loss_history) finite = finite && std::isfinite(loss);
    Check(trained.error.empty() && trained.metrics.terminal_status == "completed" && finite,
          "whole raw waveforms, Per clip, train through a strided Conv1D to a finite loss (" + trained.error + " " +
              trained.metrics.terminal_reason + ")");
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_waveform");
}

// The shortest recording through a Conv1D section on whole clips (TOFIX251
// 251.10d audit 1): the shapes take the longest recording, and each clip keeps
// its own steps through the section's windows, so a model that leaves the
// shortest no step is refused at Compile, on that layer, with the recording's
// seconds and steps and the length to take out (a batch of such clips alone
// threw in the middle of a run). The frames of a feature node count as its
// frame rule gives them. Fail-first: both graphs compiled.
void TestShortestClip(const fs::path& root) {
    std::cout << "the shortest recording through a Conv1D section\n";
    const Entry entry = WriteVaried(root / "shortest", AudioClipMode::Whole);  // 0.15 s to 0.5625 s
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_shortest", entry);
    const auto error_on = [](const cyxwiz::TrainingConfiguration& config, const std::string& node) {
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error && issue.node_name == node &&
                Has(issue.message, "leaves the shortest recording of 'clip_shortest' (the training dataset) no step"))
                return issue.message;
        return std::string();
    };
    const Params two = {{"units", "2"}};
    // 1200 samples -> 71 -> 17 -> 4 steps (pools of 4, stride 4: the node's
    // default stride is 2), and a kernel of 5; 1344 samples
    // (0.168 s) keep one step.
    const auto waveform = Compile(WaveformGraph(
        "clip_shortest", {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "80"}, {"stride", "16"}, {"padding", "valid"}}},
                          {T::MaxPool1D, {{"pool_size", "4"}, {"stride", "4"}}},
                          {T::MaxPool1D, {{"pool_size", "4"}, {"stride", "4"}}},
                          {T::Conv1D, {{"filters", "4"}, {"kernel_size", "5"}, {"padding", "valid"}}},
                          {T::GlobalAvgPool, {}},
                          {T::Dense, two}}));
    const std::string on_conv = error_on(waveform, "Layer 4");
    Check(!waveform.is_valid && Has(on_conv, "it is 0.15 s (1200 samples)") && Has(on_conv, "gets 4 steps") &&
              Has(on_conv, "take out its recordings under 0.17 s"),
          "a second Conv1D that leaves the shortest waveform no step is refused on it: " + on_conv + ErrorsOf(waveform));

    // Mel frames: a kernel one longer than the shortest recording's frames.
    const auto fitting = Compile(AudioGraph("clip_shortest", {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "3"}}},
                                                              {T::GlobalAvgPool, {}}, {T::Dense, two}}));
    Check(fitting.is_valid, "a Conv1D the shortest recording fits compiles (" + ErrorsOf(fitting) + ")");
    const auto spec = cyxwiz::AudioFeatureSpecOf(fitting.audio_preprocessing, kRate);
    const int64_t frames = cyxwiz::audio::FrameCount(spec, 1200);
    int64_t keeps = 1200;
    while (cyxwiz::audio::FrameCount(spec, keeps) < frames + 1) ++keeps;
    char under[32];
    std::snprintf(under, sizeof(under), "%.2f s", std::ceil(static_cast<double>(keeps) * 100.0 / kRate) / 100.0);
    const auto mel = Compile(AudioGraph(
        "clip_shortest", {{T::Conv1D, {{"filters", "4"}, {"kernel_size", std::to_string(frames + 1)}, {"padding", "valid"}}},
                          {T::GlobalAvgPool, {}},
                          {T::Dense, two}}));
    const std::string on_mel = error_on(mel, "Layer 1");
    Check(frames > 1 && !mel.is_valid && Has(on_mel, "(" + std::to_string(frames) + " frames)") &&
              Has(on_mel, "take out its recordings under " + std::string(under)),
          "a Conv1D longer than the shortest recording's " + std::to_string(frames) + " frames is refused on it: " +
              on_mel + ErrorsOf(mel));
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_shortest");
}

// A Validation set wired to the Data Split has its own shortest recording
// (TOFIX251 251.10d audit 1, the lead's follow-up): with the training set's
// fine, Compile refuses the wired set's on the layer that leaves it no step,
// naming the set and its part; the recipe refuses it when it was loaded or replaced
// after the compile; with that recording long enough the run trains.
// Fail-first: Compile and the recipe read only the training set's recordings.
void TestWiredShortestClip(const fs::path& root) {
    std::cout << "a wired Validation set's shortest recording through a Conv1D section\n";
    const Entry training = WriteVaried(root / "wired_train", AudioClipMode::Whole);  // 1200 to 4500 samples
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_wired_train", training);
    // Four recordings of the training classes; the last `last` samples long.
    const auto wired_set = [&](const std::string& folder, size_t last) {
        const size_t samples[] = {1500, 1700, 1900, last};
        for (size_t i = 0; i < 4; ++i)
            cyxwiz::test::WriteAudio(root / folder / (i % 2 ? "high" : "low") / ("w" + std::to_string(i) + ".wav"),
                                     cyxwiz::test::kWav, kRate,
                                     cyxwiz::test::Tone(samples[i], i % 2 ? 1800.0 : 400.0, kRate, 0.3));
        Entry entry;
        entry.folder_path = root / folder;
        entry.target_sr = kRate;
        entry.max_duration = kSeconds;
        entry.clip_mode = AudioClipMode::Whole;
        cyxwiz::LoadAudioManifest(entry);
        return entry;
    };
    // 320 samples -> 16 -> 4 steps (a pool of 4, stride 4), and a kernel of 5; 384 samples (0.048 s)
    // keep one step; the training set's shortest (1200) keeps 13.
    const Entry short_set = wired_set("wired_short", 320), long_set = wired_set("wired_long", 1200);

    // Data Input -> Data Split (the wired set on its Validation Dataset) ->
    // Data Loader -> Conv1D section -> Global Avg Pool -> Dense. (Graphs
    // that branch: test_conv1d_branches.)
    const auto graph = [] {
        Graph g;
        const Params loaded = {{"file_category", "audio"}, {"data_loaded", "true"}, {"configured", "true"}};
        Params train_params = loaded, wired_params = loaded;
        train_params["dataset_name"] = "clip_wired_train";
        wired_params["dataset_name"] = "clip_wired_val";
        const int data = g.Add(T::DataInput, "Data Input", train_params);
        const int wired = g.Add(T::DataInput, "Validation Input", wired_params);
        const int split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.75"}, {"val_ratio", "0"}, {"test_ratio", "0.25"}});
        const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "2"}});
        size_t validation_pin = 0;
        for (size_t i = 0; i < g.Node(split).inputs.size(); ++i)
            if (g.Node(split).inputs[i].name == "Validation Dataset") validation_pin = i;
        g.Link(data, split);
        g.Link(wired, split, 0, validation_pin);
        g.Link(split, loader);
        int last = loader, n = 0;
        for (const auto& [type, params] : Layers{
                 {T::Conv1D, {{"filters", "4"}, {"kernel_size", "80"}, {"stride", "16"}, {"padding", "valid"}}},
                 {T::MaxPool1D, {{"pool_size", "4"}, {"stride", "4"}}},
                 {T::Conv1D, {{"filters", "4"}, {"kernel_size", "5"}, {"padding", "valid"}}},
                 {T::GlobalAvgPool, {}}}) {
            const int layer = g.Add(type, "Layer " + std::to_string(++n), params);
            g.Link(last, layer);
            last = layer;
        }
        const int scores = g.Add(T::Dense, "Scores", {{"units", "2"}});
        g.Link(last, scores);
        const int loss = g.Add(T::CrossEntropyLoss, "Loss");
        g.Link(scores, loss);
        g.Link(loader, loss, 1, 1);
        const int adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.02"}});
        g.Link(loss, adam);
        return g;
    };
    const std::string names = "'clip_wired_val' (wired as validation)";
    const auto refused = [&](const std::string& message) {
        return Has(message, "leaves the shortest recording of " + names + " no step") &&
               Has(message, "it is 0.040 s (320 samples)") && Has(message, "gets 4 steps") &&
               Has(message, "take out its recordings under 0.048 s");
    };
    const auto error_on_layer_3 = [&](const cyxwiz::TrainingConfiguration& config) {
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error && issue.node_name == "Layer 3") return issue.message;
        return std::string();
    };

    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterAudioDataset("clip_wired_val", short_set);
    const auto refused_config = Compile(graph());
    Check(refused_config.dataset_roles.dev.dataset_name == "clip_wired_val" && !refused_config.is_valid &&
              refused(error_on_layer_3(refused_config)) && !Has(ErrorsOf(refused_config), "(the training dataset)"),
          "Compile refuses the wired set's shortest recording on the layer, naming the set: " +
              ErrorsOf(refused_config));

    registry.RegisterAudioDataset("clip_wired_val", long_set);
    auto config = Compile(graph());
    Check(config.is_valid, "the wired set with its recording long enough compiles (" + ErrorsOf(config) + ")");
    config.epochs = 2;
    // Replaced after the compile: the recipe refuses it as Compile would.
    registry.RegisterAudioDataset("clip_wired_val", short_set);
    const Trained replaced = Train(training, config, root / "wired_run");
    Check(refused(replaced.error), "the recipe refuses a wired set replaced after the compile: " + replaced.error);
    registry.RegisterAudioDataset("clip_wired_val", long_set);
    const Trained trained = Train(training, config, root / "wired_run");
    Check(trained.error.empty() && trained.metrics.terminal_status == "completed",
          "with the recording long enough the run trains (" + trained.error + " " + trained.metrics.terminal_reason +
              ")");
    registry.UnregisterAudioDataset("clip_wired_val");
    registry.UnregisterAudioDataset("clip_wired_train");
}

// Head clips of the raw waveform (TOFIX251 251.10d): every clip is the cap's
// samples (a shorter recording padded with silence, as the Data Input says),
// so the model's input is [cap, 1] whatever the longest recording, and no
// layer reads lengths (the export and Run Test read every sample too).
// Catches: the waveform shaped by the longest recording in Head mode, lengths
// read under a cap, a Head run that does not train.
void TestHeadWaveform(const fs::path& root) {
    std::cout << "Head clips of the raw waveform\n";
    const Entry entry = WriteVaried(root / "waveform_head", AudioClipMode::Head);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_waveform_head", entry);
    const size_t cap = static_cast<size_t>(kRate * kSeconds), longest = 1200 + 300 * 11;
    auto config = Compile(WaveformGraph("clip_waveform_head",
                                        {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "80"}, {"stride", "16"},
                                                      {"padding", "valid"}}},
                                         {T::BatchNorm, {}},
                                         {T::ReLU, {}},
                                         {T::GlobalAvgPool, {}},
                                         {T::Dense, {{"units", "2"}}}}));
    const auto reads = cyxwiz::LayersReadingSequenceLengths(config);
    const bool none = std::none_of(reads.begin(), reads.end(), [](bool r) { return r; });
    Check(config.is_valid && config.audio_preprocessing.clip_mode == AudioClipMode::Head &&
              config.input_shape == std::vector<size_t>({cap, 1}) && cap < longest && none,
          "Head waveform clips are [" + std::to_string(cap) + ", 1], not the longest recording's " +
              std::to_string(longest) + ", and no layer reads lengths: " + ErrorsOf(config));
    if (config.is_valid) {
        config.epochs = 3;
        const Trained trained = Train(entry, config, root / "waveform_head_run");
        bool finite = !trained.metrics.loss_history.empty();
        for (const float loss : trained.metrics.loss_history) finite = finite && std::isfinite(loss);
        Check(trained.error.empty() && trained.metrics.terminal_status == "completed" && finite,
              "Head waveform clips train to a finite loss (" + trained.error + " " + trained.metrics.terminal_reason +
                  ")");
    }
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_waveform_head");
}

// Whole clips pooled over time (TOFIX251 251.10a): features -> Global Avg
// Pool (mean, or mean + std) or Global Max Pool -> Dense compiles with no
// warning, the pool reads each clip's frames, mean + std gives the Dense
// twice the bins, and each clip of a padded batch gives what it gives alone
// (its own frames only). Fail-first: before, a global pool on the frames was
// refused, and a pool that read the padding would give another value.
void TestWholePooling(const fs::path& root) {
    std::cout << "whole clips pooled over their own frames\n";
    const Entry entry = WriteVaried(root / "whole_pooled", AudioClipMode::Whole);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_whole_pooled", entry);
    const auto warnings = [](const cyxwiz::TrainingConfiguration& config) {
        std::string text;
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "Whole clip")) text += issue.message;
        return text;
    };
    struct Variant {
        const char* name;
        T type;
        Params params;
        size_t widths;
    };
    const std::vector<Variant> variants = {{"Global Avg Pool (mean)", T::GlobalAvgPool, {{"statistics", "mean"}}, 1},
                                           {"Global Max Pool", T::GlobalMaxPool, {}, 1},
                                           {"Global Avg Pool (mean + std)", T::GlobalAvgPool, {{"statistics", "mean_std"}}, 2}};
    for (const auto& v : variants) {
        const std::string name = v.name;
        const auto config = Compile(AudioGraph("clip_whole_pooled", {{v.type, v.params}, {T::Dense, {{"units", "2"}}}}));
        Check(config.is_valid && warnings(config).empty(),
              name + " -> Dense on whole clips compiles with no warning (" + ErrorsOf(config) + warnings(config) + ")");
        if (!config.is_valid) continue;
        const size_t bins = config.input_shape.at(1);
        const auto reads = cyxwiz::LayersReadingSequenceLengths(config);
        Check(cyxwiz::PoolsSequenceSteps(config, 0) && !reads.empty() && reads.front(),
              name + ": pools the frames and reads each clip's frames");
        Check(config.layers[0].output_shape == std::vector<size_t>{v.widths * bins} &&
                  config.layers[1].input_shape == std::vector<size_t>{v.widths * bins},
              name + ": the Dense reads " + std::to_string(v.widths) + " x " + std::to_string(bins) + " values");
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        Check(built.ok(), name + ": builds (" + built.error_message + ")");
        if (!built.ok()) continue;
        cyxwiz::IExecutableModel& model = *built.model;
        model.SetTraining(false);
        auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
        batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        batcher->BeginEpoch(3);
        double worst = 0.0;
        size_t compared = 0, shorter = 0;
        while (!batcher->IsEpochComplete()) {
            const cyxwiz::Batch b = batcher->GetNextBatch();
            if (b.size == 0) break;
            const auto own = Lengths(b);
            const size_t frames = b.data.Shape()[1];
            model.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(b.lengths, frames));
            const auto pooled = Values(model.Forward(b.data));
            const auto data = Values(b.data);
            for (size_t i = 0; i < b.size; ++i) {
                const size_t n = static_cast<size_t>(own.at(i));
                shorter += n < frames ? 1 : 0;
                const std::vector<float> clip(data.begin() + static_cast<std::ptrdiff_t>(i * frames * bins),
                                              data.begin() + static_cast<std::ptrdiff_t>((i * frames + n) * bins));
                const auto alone = Values(model.Forward(cyxwiz::Tensor({1, n, bins}, clip.data())));
                for (size_t j = 0; j < alone.size(); ++j)
                    worst = std::max(worst, std::fabs(static_cast<double>(pooled.at(i * alone.size() + j)) - alone[j]));
                ++compared;
            }
        }
        std::printf("    %-30s %zu clips (%zu padded), worst %.2e\n", name.c_str(), compared, shorter, worst);
        Check(compared > 0 && shorter > 0 && worst <= 1e-5,
              name + ": each clip of a padded batch gives what it gives alone (" + std::to_string(shorter) +
                  " padded clips)");
    }
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_whole_pooled");
}

// A whole Conv1D section on whole clips (TOFIX251 251.10b): Conv1D (dilation
// 2) -> ReLU -> Max Pool 1D -> Conv1D (groups 2, stride 2) -> Avg Pool 1D ->
// Global Avg Pool (mean + std) or Global Max Pool -> Dense. Every window layer
// and the close read the lengths, and each clip of a padded batch gives what
// it gives alone through the model the Engine builds. Fail-first: Conv1D read
// the padding as silence, so a padded clip gave another value than alone.
cyxwiz::test::audio_graph::Layers ConvSection(T close, const Params& close_params) {
    return {{T::Conv1D, {{"filters", "8"}, {"kernel_size", "3"}, {"dilation", "2"}, {"padding", "same"}}},
            {T::ReLU, {}},
            {T::MaxPool1D, {{"pool_size", "3"}, {"stride", "1"}, {"padding", "1"}}},
            {T::Conv1D, {{"filters", "4"}, {"kernel_size", "3"}, {"stride", "2"}, {"groups", "2"}, {"padding", "same"}}},
            {T::AvgPool1D, {{"pool_size", "3"}, {"stride", "1"}, {"padding", "1"}}},
            {close, close_params},
            {T::Dense, {{"units", "2"}}}};
}

void TestWholeConvSection(const fs::path& root) {
    std::cout << "whole clips through a Conv1D section\n";
    const Entry entry = WriteVaried(root / "whole_conv", AudioClipMode::Whole);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_whole_conv", entry);
    const std::vector<std::pair<std::string, std::pair<T, Params>>> closes = {
        {"closing mean + std", {T::GlobalAvgPool, {{"statistics", "mean_std"}}}},
        {"closing max", {T::GlobalMaxPool, {}}},
    };
    for (const auto& [name, close] : closes) {
        const auto config = Compile(AudioGraph("clip_whole_conv", ConvSection(close.first, close.second)));
        bool warned = false;
        for (const auto& issue : config.issues)
            warned = warned || (issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "Whole clip"));
        Check(config.is_valid && !warned, name + ": the section on whole clips compiles with no warning (" +
                                              ErrorsOf(config) + ")");
        if (!config.is_valid) continue;
        const auto reads = cyxwiz::LayersReadingSequenceLengths(config);
        Check(reads.size() == 7 && reads[0] && !reads[1] && reads[2] && reads[3] && reads[4] && reads[5] && !reads[6],
              name + ": every Conv1D and pool and the close read each clip's frames, ReLU and Dense do not");
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        Check(built.ok(), name + ": builds (" + built.error_message + ")");
        if (!built.ok()) continue;
        cyxwiz::IExecutableModel& model = *built.model;
        model.SetTraining(false);
        const size_t bins = config.input_shape.at(1);
        auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
        batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        batcher->BeginEpoch(3);
        double worst = 0.0;
        size_t compared = 0, shorter = 0;
        while (!batcher->IsEpochComplete()) {
            const cyxwiz::Batch b = batcher->GetNextBatch();
            if (b.size == 0) break;
            const auto own = Lengths(b);
            const size_t frames = b.data.Shape()[1];
            model.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(b.lengths, frames));
            const auto scores = Values(model.Forward(b.data));
            const auto data = Values(b.data);
            for (size_t i = 0; i < b.size; ++i) {
                const size_t n = static_cast<size_t>(own.at(i));
                shorter += n < frames ? 1 : 0;
                const std::vector<float> clip(data.begin() + static_cast<std::ptrdiff_t>(i * frames * bins),
                                              data.begin() + static_cast<std::ptrdiff_t>((i * frames + n) * bins));
                const auto alone = Values(model.Forward(cyxwiz::Tensor({1, n, bins}, clip.data())));
                for (size_t j = 0; j < alone.size(); ++j)
                    worst = std::max(worst, std::fabs(static_cast<double>(scores.at(i * alone.size() + j)) - alone[j]));
                ++compared;
            }
        }
        std::printf("    %-20s %zu clips (%zu padded), worst %.2e\n", name.c_str(), compared, shorter, worst);
        Check(compared > 0 && shorter > 0 && worst <= 1e-5,
              name + ": each clip of a padded batch gives through the section what it gives alone (" +
                  std::to_string(shorter) + " padded clips)");

        auto train = config;
        train.epochs = 4;
        const Trained trained = Train(entry, train, root / "whole_conv_run");
        bool finite = !trained.metrics.loss_history.empty();
        for (const float loss : trained.metrics.loss_history) finite = finite && std::isfinite(loss);
        Check(trained.error.empty() && trained.metrics.terminal_status == "completed" && finite,
              name + ": the section on whole clips trains to a finite loss (" + trained.error + " " +
                  trained.metrics.terminal_reason + ")");
    }
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_whole_conv");
}

void TestWholeTrains(const fs::path& root) {
    std::cout << "a whole-clip run trains\n";
    const Entry entry = WriteVaried(root / "whole_train", AudioClipMode::Whole);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_whole_train", entry);
    // The global pools read each clip's own frames (TOFIX251 251.10a).
    const std::vector<std::pair<std::string, std::pair<T, Params>>> firsts = {
        {"LSTM", {T::LSTM, {{"hidden_size", "8"}}}},
        {"Global Avg Pool (mean + std)", {T::GlobalAvgPool, {{"statistics", "mean_std"}}}},
        {"Global Max Pool", {T::GlobalMaxPool, {}}},
    };
    for (const auto& [name, first] : firsts) {
        auto config = Compile(AudioGraph("clip_whole_train", {first, {T::Dense, {{"units", "2"}}}}));
        config.epochs = 4;
        const Trained trained = config.is_valid ? Train(entry, config, root / "whole_train_run") : Trained{};
        bool finite = !trained.metrics.loss_history.empty();
        for (const float loss : trained.metrics.loss_history) finite = finite && std::isfinite(loss);
        Check(config.is_valid && trained.error.empty() && trained.metrics.terminal_status == "completed" && finite,
              name + " -> Dense on whole clips completes with a finite loss (" + ErrorsOf(config) + trained.error +
                  " " + trained.metrics.terminal_reason + ")");
    }
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_whole_train");
}

void TestRecordedByName() {
    std::cout << "the checkpoint records the clip mode by name\n";
    cyxwiz::AudioPreparation trained;
    trained.feature = cyxwiz::AudioFeatureType::MelSpectrogram;
    trained.spec.sample_rate = kRate;
    trained.clip_samples = 2000;
    trained.clip = "random";
    const cyxwiz::AudioPreparation read = cyxwiz::AudioPreparationFromJson(cyxwiz::AudioPreparationToJson(trained));
    Check(read.clip == "random" && cyxwiz::AudioPreparationChange(trained, read).empty(), "the word reads back");

    cyxwiz::AudioPreparation older = trained;
    older.clip = "start_zero_pad";
    cyxwiz::AudioPreparation head = trained;
    head.clip = "head";
    const std::string refused = cyxwiz::AudioPreparationChange(older, head);
    Check(Has(refused, "older Engine") && Has(refused, "(head)"),
          "a model an older Engine trained with the padding read as sound is refused by name: " + refused);

    cyxwiz::AudioPreparation whole = trained, other = trained;
    whole.clip = other.clip = "whole";
    other.clip_samples = 9000;
    Check(cyxwiz::AudioPreparationChange(whole, other).empty(),
          "whole clips: another set's longest recording is no other preparation");
    const std::string mode = cyxwiz::AudioPreparationChange(whole, head);
    Check(Has(mode, "(head)") && Has(mode, "(whole clip)"), "another clip mode is refused by name: " + mode);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_clip_policy")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_clip_policy_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry tones = WriteClips(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("audio_clip_policy", tones);
        Entry long_clips = tones;
        long_clips.max_duration = 6.0f;  // room for the 5 s window's frames
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("clip_features", long_clips);
        TestClipBounds();
        TestWindows();
        TestFeaturesAreTheClips();
        TestRandomReplays(root);
        TestSkipBatches(root);
        TestWholeBatches(root);
        TestWholeCompile(root);
        TestWholePooling(root);
        TestWaveformCompile(root);
        TestHeadWaveform(root);
        TestShortestClip(root);
        TestWiredShortestClip(root);
        TestWholeConvSection(root);
        TestWholeTrains(root);
        TestRecordedByName();
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("clip_features");
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("audio_clip_policy");
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Audio clip policy passed\n";
    return 0;
}
