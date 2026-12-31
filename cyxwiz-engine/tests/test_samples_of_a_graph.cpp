// What Explore > Samples says about the graph on the canvas: the part of the
// split each sample is in (sample_parts.h), as training draws it, and what
// the model hears of a recording (heard_clip.h), as the prepared set holds it.

#include "audio_file_test_util.h"
#include "oracle/oracle_test.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/heard_clip.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sample_parts.h"
#include "../src/core/sample_split.h"
#include "../src/core/sound_gallery_presentation.h"
#include "../src/core/sound_index.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using cyxwiz::test::Tone;
using cyxwiz::test::WriteAudio;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::vector<size_t> RowsOf(const cyxwiz::samples::Category& parts, int32_t part) {
    std::vector<size_t> rows;
    for (size_t r = 0; r < parts.of_row.size(); ++r)
        if (parts.of_row[r] == part) rows.push_back(r);
    return rows;
}

void TestParts() {
    std::printf("The parts of the split\n");
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "digits";
    config.train_ratio = 0.7f;
    config.val_ratio = 0.2f;
    config.test_ratio = 0.1f;
    config.split_seed = 9;
    std::vector<int> labels(100);
    std::vector<int64_t> groups(100);
    for (size_t i = 0; i < labels.size(); ++i) {
        labels[i] = static_cast<int>(i % 5);
        groups[i] = static_cast<int64_t>(i / 10);
    }
    std::vector<size_t> usable(99);  // the last one cannot be read
    std::iota(usable.begin(), usable.end(), size_t{0});
    const auto parts = cyxwiz::PartsOfSamples(config, "digits", usable, labels);
    const auto drawn = cyxwiz::SplitSamples(usable, labels, cyxwiz::AudioTrainingSplit(config));
    Check(parts && parts->values == std::vector<std::string>({"train", "validation", "test"}), "three parts");
    Check(parts && RowsOf(*parts, 0) == drawn.train && RowsOf(*parts, 1) == drawn.val && RowsOf(*parts, 2) == drawn.test,
          "each as training draws it");
    Check(parts && parts->of_row[99] == -1, "a sample training cannot read is in none");
    const auto grouped = cyxwiz::PartsOfSamples(config, "digits", usable, labels, groups);
    bool together = grouped.has_value();
    for (size_t i = 0; together && i < 99; ++i) together = grouped->of_row[i] == grouped->of_row[i / 10 * 10];
    Check(together, "a group column keeps its groups together");
    Check(!cyxwiz::PartsOfSamples(config, "other", usable, labels) && cyxwiz::PartsKey(config, "other").empty(),
          "a set the graph does not read has none");
    const std::string key = cyxwiz::PartsKey(config, "digits");
    config.split_seed = 10;
    Check(!key.empty() && cyxwiz::PartsKey(config, "digits") != key, "another seed draws other parts");
    Check(cyxwiz::PartsOfSamples(config, "digits", {}, {})->of_row.empty(), "a set of nothing");
}

void TestPartsShown(const Entry& entry) {
    std::printf("The parts as a column of the page\n");
    cyxwiz::samples::Category parts{"part", {"train", "validation", "test"}, std::vector<int32_t>(entry.manifest->rows.size(), 0)};
    const cyxwiz::sound_gallery::Recordings recordings(cyxwiz::BuildSoundIndex(entry), parts);
    const auto& categories = recordings.Categories();
    Check(categories.size() == 3 && categories[1].name == "part" && categories[2].name == "part of the split",
          "a set that has a column part keeps it, and the split's is told apart");
}

std::vector<float> Stored(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features, size_t row) {
    cyxwiz::PreparedAudioSpec spec;
    spec.kind = cyxwiz::PreparedAudioKind::Waveform;
    spec.sample_rate = entry.target_sr;
    spec.clip_mode = entry.clip_mode;
    spec.clip_samples = cyxwiz::AudioSetClipSamples(entry);
    spec.features = features;
    const auto made = cyxwiz::PrepareAudioSet(entry, spec);
    if (!made.set) throw std::runtime_error(made.error);
    const size_t at = static_cast<size_t>(made.set->RowOf(row));
    return {made.set->Values(at), made.set->Values(at) + made.set->Length(at)};
}

double Furthest(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::abs(static_cast<double>(a[i]) - b[i]));
    return most;
}

void TestHeard(Entry entry) {
    std::printf("What the model hears\n");
    const auto file = [&](const char* path) {
        for (size_t r = 0; r < entry.manifest->rows.size(); ++r)
            if (entry.manifest->rows[r].path == path) return r;
        throw std::runtime_error(path);
    };
    const size_t same = file("same.wav"), other = file("other.wav"), broken = file("broken.wav");
    const auto plain = cyxwiz::HearClip(entry, {}, same);
    Check(plain.sound.error.empty() && plain.sound.samples->size() == 8000, "the first second of two: " + plain.what);
    Check(Has(plain.what, "At the file's 8 kHz.") && Has(plain.what, "Cut to its first 1.00 s."), "and says so");
    const auto resampled = cyxwiz::HearClip(entry, {}, other);
    Check(resampled.sound.sample_rate == 8000 && Has(resampled.what, "Read at 8 kHz.") &&
              Has(resampled.what, "Filled with silence to 1.00 s."),
          "a file of 11.025 kHz at the Data Input's rate: " + resampled.what);

    // Whole recordings, as the prepared set stores them.
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::AudioPreprocessingConfig features;
    features.has_feature_node = true;
    features.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    features.spec.n_fft = 256;
    features.clip_mode = entry.clip_mode;
    for (const size_t row : {same, other}) {
        const double off = Furthest(*cyxwiz::HearClip(entry, {}, row).sound.samples, Stored(entry, features, row));
        Check(off < 1e-6, "the samples of the prepared set, to " + std::to_string(off));
    }
    features.voice_activity = cyxwiz::AudioVoiceActivity{};
    const auto trimmed = cyxwiz::HearClip(entry, features.voice_activity, same);
    const auto stored = Stored(entry, features, same);
    Check(Furthest(*trimmed.sound.samples, stored) < 1e-6 && stored.size() < 16000,
          "without its silence too, " + std::to_string(stored.size()) + " of 16000 samples: " + trimmed.what);
    Check(Has(trimmed.what, " of silence taken out."), "and says how much");
    const auto none = cyxwiz::HearClip(entry, {}, broken);
    Check(!none.sound.samples && Has(none.sound.error, "The model does not hear it: training leaves it out"), none.sound.error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_samples_of_a_graph")) return 1;
    const fs::path project = fs::temp_directory_path() / "cyxwiz_samples_of_a_graph_test";
    std::error_code ec;
    fs::remove_all(project, ec);
    cyxwiz::SetProjectCacheRoot(project);
    try {
        TestParts();
        const fs::path set = project / "set";
        // Half a second of silence, one of sound, half a second of silence.
        std::vector<float> sound(4000, 0.0f);
        const auto tone = Tone(8000, 440.0, 8000, 0.3);
        sound.insert(sound.end(), tone.begin(), tone.end());
        sound.resize(16000, 0.0f);
        WriteAudio(set / "same.wav", cyxwiz::test::kWav, 8000, sound);
        WriteAudio(set / "other.wav", cyxwiz::test::kWav, 11025, Tone(5000, 300.0, 11025));
        std::ofstream(set / "broken.wav") << "no sound";
        std::ofstream(set / "list.csv") << "file,label,part\nsame.wav,a,left\nother.wav,b,right\nbroken.wav,a,left\n";
        Entry entry;
        entry.folder_path = set;
        entry.csv_path = set / "list.csv";
        entry.labeled_subdirs = false;
        entry.group_col = "part";
        entry.target_sr = 8000;
        entry.max_duration = 1.0f;
        cyxwiz::LoadAudioManifest(entry);
        TestPartsShown(entry);
        TestHeard(entry);
    } catch (const std::exception& e) {
        Check(false, std::string("unexpected: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot("");
    fs::remove_all(project, ec);
    std::printf(failures == 0 ? "[PASS] samples of a graph\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
