// Explore > Profile of an audio dataset: its counts, lengths and levels, the
// same by a category column, what was found and of whom, all from the index
// (sound_profile_presentation.h); the statistics of the graph's features on
// the training recordings and the prepared sets in cache/audio
// (sound_feature_stats.h). The last part is the 400 recordings of
// examples/datasets/spoken_digits. And what a graph makes of the recordings that
// a column of a table names (graph_sounds.h): the steps behind its pin, and the
// part of the split that each is in.

#include "audio_file_test_util.h"
#include "data_column_test_util.h"
#include "oracle/oracle_test.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_types.h"
#include "../src/core/graph_sounds.h"
#include "../src/core/path_text.h"
#include "../src/core/prepared_audio_reader.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_pins.h"
#include "../src/core/sound_feature_stats.h"
#include "../src/core/sound_index.h"
#include "../src/core/sound_profile_presentation.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace sp = cyxwiz::sound_profile;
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

Entry Load(const fs::path& folder, const fs::path& csv = {}, const std::string& group = {}) {
    Entry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = csv.empty();
    entry.csv_path = csv;
    entry.group_col = group;
    entry.target_sr = 8000;
    entry.max_duration = 1.0f;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

std::string TileText(const sp::View& view, const std::string& label) {
    for (const sp::Tile& tile : view.tiles)
        if (tile.label == label) return tile.value + " | " + tile.note;
    return "no tile";
}

const sp::Finding* FindingOf(const sp::View& view, const std::string& check) {
    for (const sp::Finding& finding : view.findings)
        if (finding.check == check) return &finding;
    return nullptr;
}

int64_t Total(const sp::Histogram& h) { return std::accumulate(h.counts.begin(), h.counts.end(), int64_t{0}); }

cyxwiz::AudioPreprocessingConfig Mel(int bands) {
    cyxwiz::AudioPreprocessingConfig settings;
    settings.has_feature_node = true;
    settings.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    settings.spec.sample_rate = 8000;
    settings.spec.n_fft = 256;
    settings.spec.hop_length = 64;
    settings.spec.n_mels = bands;
    settings.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    return settings;
}

void TestHistogram() {
    std::printf("A histogram\n");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const sp::Histogram h = sp::MakeHistogram({0.19, 0.5, 0.52, 1.31, nan, -std::numeric_limits<double>::infinity()}, 24);
    Check(Total(h) == 4, "a value that is no number is in no bin");
    Check(h.counts.size() <= 24 && h.lo <= 0.19 && h.hi > 1.31 && h.lo > 0.0, "round bins around the values");
    const double width = (h.hi - h.lo) / static_cast<double>(h.counts.size());
    Check(std::abs(width - 0.05) < 1e-12 || std::abs(width - 0.1) < 1e-12, "of a round width");
    Check(sp::MakeHistogram({}).counts.empty() && sp::MakeHistogram({nan}).counts.empty(), "nothing to count, no bin");
    const sp::Histogram one = sp::MakeHistogram({0.5, 0.5, 0.5});
    Check(Total(one) == 3 && one.counts.size() <= 24, "one value many times is one bin of all");
    const sp::Histogram below = sp::MakeHistogram({-49.6, -21.0, 0.0});
    Check(Total(below) == 3 && below.lo <= -49.6 && below.hi > 0.0, "decibels, below zero");
}

void TestSmallSets(const fs::path& project) {
    std::printf("Sets of few recordings\n");
    WriteAudio(project / "one/a/only.wav", cyxwiz::test::kWav, 16000, Tone(16000, 300.0, 16000), 1);
    sp::Input in;
    in.index = cyxwiz::BuildSoundIndex(Load(project / "one"));
    in.sample_rate = 8000;
    in.sets_listed = true;
    sp::View view = sp::Build(in);
    Check(TileText(view, "Recordings") == "1 | 1 class, 1 each", TileText(view, "Recordings"));
    Check(TileText(view, "Total length") == "1.0 s | 1.00 s to 1.00 s, mean 1.00 s" || Has(TileText(view, "Total length"), "mean 1.00 s"),
          TileText(view, "Total length"));
    Check(TileText(view, "Format") == "16 kHz | one channel, all the same; read at 8 kHz", TileText(view, "Format"));
    Check(TileText(view, "To look at") == "0 | nothing found", TileText(view, "To look at"));
    Check(view.categories == std::vector<std::string>{"class"} && view.groups.size() == 1 && view.balance.empty(),
          "one class: nothing to balance");
    Check(!view.can_measure && Has(view.measure_reason, "no Mel Spectrogram"), "Measure says why not: " + view.measure_reason);
    Check(!view.can_use && !view.use_reason.empty(), "Use in Normalize too");
    Check(Has(view.sets_note, "None yet"), view.sets_note);
    Check(view.findings.size() == 1 && view.findings[0].check.empty() &&
              view.findings[0].text == "No clipped recording, and no two are the same.",
          "nothing found is said");

    Entry bare;
    bare.folder_path = project / "one";
    bare.labeled_subdirs = false;
    bare.target_sr = 8000;
    cyxwiz::LoadAudioManifest(bare);
    in.index = cyxwiz::BuildSoundIndex(bare);
    view = sp::Build(in);
    Check(view.categories.empty() && view.category == -1 && view.groups.empty() && TileText(view, "Recordings") == "1 | no labels",
          "a set without category columns has no table");

    WriteAudio(project / "broken/a/silent.wav", cyxwiz::test::kWav, 8000, std::vector<float>(800, 0.0f));
    std::ofstream(project / "broken/a/x.wav") << "no sound";
    in.index = cyxwiz::BuildSoundIndex(Load(project / "broken"));
    view = sp::Build(in);
    Check(TileText(view, "Cannot be read") == "1 | training leaves them out" && Total(view.lengths) == 1 &&
              TileText(view, "To look at") == "1 | quiet or long silence",
          "a file that cannot be read is counted, and in no histogram");
    Check(view.levels.counts.empty() && view.groups.at(0).level == "silent" && view.groups.at(0).count == "2",
          "only silence has no level");
    Check(FindingOf(view, "unreadable") && FindingOf(view, "unreadable")->text == "1 cannot be read.", "and it is listed");
    Check(sp::Build({}).tiles.empty(), "no index, no page");
}

void TestBands(const fs::path& project) {
    std::printf("The statistics of the features\n");
    // Eight loud recordings and two faint ones, which are the test part.
    for (int i = 0; i < 10; ++i)
        WriteAudio(project / "bands/a" / ("r" + std::to_string(i) + ".wav"), cyxwiz::test::kWav, 8000,
                   Tone(4000, 200.0 + 40.0 * i, 8000, i < 8 ? 0.5 : 0.001));
    const Entry entry = Load(project / "bands");
    const auto features = Mel(12);
    cyxwiz::SampleSplitSettings split{0.8f, 0.0f, 0.2f, false, 5};
    split.shuffle = false;
    bool measuring = false;
    const auto stats = cyxwiz::MeasureSoundFeatures(entry, features, split, [&] { measuring = true; }, [] { return false; });
    Check(stats.error.empty() && stats.mean.size() == 12 && stats.std_dev.size() == 12 && measuring,
          "one mean and spread a band " + stats.error);
    Check(stats.measured_on == 8 && stats.usable == 10, "on the training recordings only");
    cyxwiz::SampleSplitSettings all{1.0f, 0.0f, 0.0f, false, 5};
    const auto of_all = cyxwiz::MeasureSoundFeatures(entry, features, all, {}, [] { return false; });
    Check(of_all.measured_on == 10 && of_all.mean[0] < stats.mean[0] - 1.0, "the faint test recordings do not count");
    const auto stopped = cyxwiz::MeasureSoundFeatures(entry, Mel(10), split, {}, [] { return true; });
    Check(stopped.error.empty() && stopped.mean.empty(), "stopped: no numbers, and no error");

    // What a run's own Per bin measures.
    cyxwiz::PreparedAudioReader reader(entry, features, 4, "test");
    cyxwiz::RoleTransform transform;
    transform.normalize = true;
    transform.statistics = "per_bin";
    reader.SetNormalize(transform);
    reader.PrepareData({});
    reader.PrepareFittedSteps({}, true, {0, 1, 2, 3, 4, 5, 6, 7}, {});
    Check(reader.BinStatistics() && reader.BinStatistics()->mean == stats.mean && reader.BinStatistics()->std == stats.std_dev,
          "the numbers a run normalizes by");

    const std::string key = cyxwiz::PreparedAudioKeyInUse(entry, features);
    const auto sets = cyxwiz::ListPreparedAudioSets(entry, key);
    Check(sets.size() == 1 && sets[0].in_use && sets[0].bytes > 0 && sets[0].sample_rate == 8000 &&
              sets[0].settings == "Mel Spectrogram, n_fft 256, hop 64, 12 bands",
          "Measure made the set the graph trains from: " + (sets.empty() ? std::string("none") : sets[0].settings));
    const auto other = cyxwiz::ListPreparedAudioSets(entry, cyxwiz::PreparedAudioKeyInUse(entry, Mel(20)));
    Check(other.size() == 1 && !other[0].in_use, "with 20 bands the graph trains from another");
    Check(cyxwiz::ListPreparedAudioSets(Load(project / "one"), {}).empty(), "a set of another number of recordings is not listed");
    Check(cyxwiz::PreparedSettingsLine("waveform") == "the sound itself" && cyxwiz::AudioFeatureTitle("MFCC") == "MFCC", "names");

    sp::Input in;
    in.index = cyxwiz::BuildSoundIndex(entry);
    in.sample_rate = 8000;
    in.features = {true, "Mel Spectrogram", 12, true, 60.0, 4000.0, true, "same", true};
    in.sets = sets;
    in.sets_listed = true;
    sp::View view = sp::Build(in);
    Check(view.can_measure && view.mean.empty() && Has(view.bands_note, "12 Mel bands"), view.bands_note);
    Check(view.can_use && Has(view.use_reason, "Per bin"), view.use_reason);
    in.step = sp::Input::Step::Preparing;
    Check(sp::Build(in).running && !sp::Build(in).can_measure, "one measurement at a time");
    in.step = sp::Input::Step::Idle;
    in.mean = stats.mean;
    in.std_dev = stats.std_dev;
    in.measured_on = stats.measured_on;
    in.usable = stats.usable;
    in.frames = stats.frames;
    in.features.statistics = "per_bin";
    view = sp::Build(in);
    Check(view.mean.size() == 12 && view.low[3] <= view.mean[3] && view.high[3] >= view.mean[3] && view.band_lo == "60 Hz" &&
              view.band_hi == "4 kHz",
          "the chart, between its bands' ends");
    Check(Has(view.bands_note, "on the 8 training recordings only"), view.bands_note);
    Check(view.uses_them && !view.can_use, "Normalize scales by them already");
    Check(view.sets.size() == 1 && view.sets[0].in_use && view.sets[0].rate == "8 kHz" && view.sets_note.empty(), "the set in use");
    in.features = {true, "MFCC", 13, false, 0.0, 0.0, false, "", false};
    in.mean.clear();
    view = sp::Build(in);
    Check(view.bands_title == "Feature statistics" && Has(view.bands_note, "13 values the MFCC gives a frame") && !view.can_use &&
              Has(view.use_reason, "no Normalize"),
          "other features have values, not bands");
}

// What the graph makes of the recordings of a table's column, and the part each
// is in: that of the rows that name it.
void TestTable(const fs::path& project) {
    std::printf("The recordings of a table\n");
    using data_columns_test::TableOf, data_columns_test::Texts;
    const std::string name = "talks";
    const fs::path folder = project / "table";
    // Twelve rows of six recordings, each in two rows of one speaker, and the
    // last of them a copy of the first; then a name without a file.
    std::vector<std::optional<std::string>> files, speakers, words;
    for (int i = 0; i < 6; ++i)
        WriteAudio(folder / ("t" + std::to_string(i) + ".wav"), cyxwiz::test::kWav, 8000, Tone(4000, 200.0 + 60.0 * (i % 5), 8000, 0.1 + 0.1 * (i % 5)));
    for (int row = 0; row < 13; ++row) {
        files.push_back(row == 12 ? "gone.wav" : "t" + std::to_string(row % 6) + ".wav");
        speakers.push_back("s" + std::to_string(row == 12 ? 0 : row % 6));
        words.push_back("word " + std::to_string(row));
    }
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterArrowTable(TableOf({{"take", Texts(files)}, {"speaker", Texts(speakers)}, {"word", Texts(words)}}), name);
    const auto table = registry.GetArrowDataset(name)->GetArrowTable();
    const auto index = cyxwiz::BuildSoundIndex({table, "take", cyxwiz::PathText(folder)});

    cyxwiz::TrainingConfiguration config;
    config.dataset_name = config.loader_pins.set_name = name;
    config.train_ratio = 0.5f;
    config.val_ratio = config.test_ratio = 0.25f;
    config.stratified = false;
    cyxwiz::DataPin heard;
    heard.name = "heard";
    heard.type = cyxwiz::kSoundType;
    heard.columns = {"take"};
    config.loader_pins.pins = {heard};
    config.loader_pins.sounds["heard"].features = Mel(12);
    config.preprocessing.has_normalization = true;
    config.preprocessing.norm_part = "other";

    const auto sounds = cyxwiz::SoundsOfGraph(config, name, "take");
    Check(sounds.features == &config.loader_pins.sounds["heard"].features && sounds.pin == "heard" && !sounds.scaled,
          "the steps are those behind the pin that reads the column; a Normalize of another pin does not scale them");
    config.preprocessing.norm_part = "heard";
    Check(cyxwiz::SoundsOfGraph(config, name, "take").scaled, "its own does");
    Check(!cyxwiz::SoundsOfGraph(config, name, "other").features && !cyxwiz::SoundsOfGraph(config, "another", "take").features &&
              !cyxwiz::SoundsOfGraph(config, name, "").features && cyxwiz::SoundPartsKey(config, name, "other").empty(),
          "a column that no pin reads, or of another table, is not read");
    Check(cyxwiz::SoundColumnToShow(config, "take") == "take" && cyxwiz::SoundColumnToShow(config, "unread") == "take" &&
              cyxwiz::SoundColumnToShow({}, "take").empty(),
          "the steps shown are those of a column that is read");

    // One row at a time: a recording can be in rows of two parts.
    const auto expect = [&](const std::string& what) {
        const auto of_row = cyxwiz::RunRowParts(config, table, {});
        const auto parts = cyxwiz::PartsOfSounds(config, name, *index);
        if (!parts) return Check(false, what + ": the parts are known");
        std::string wrong;
        std::vector<size_t> train;
        for (size_t i = 0; i < 6; ++i) {
            const int first = of_row[i], second = of_row[i + 6];
            const std::string wanted = first == second ? std::vector<std::string>{"train", "validation", "test"}[static_cast<size_t>(first)] : "several parts";
            const int32_t is = parts->of_row[i];
            if (is < 0 || parts->values[static_cast<size_t>(is)] != wanted) wrong += " t" + std::to_string(i) + " not " + wanted;
            if (first == 0 || second == 0) train.push_back(i);
        }
        Check(wrong.empty() && parts->of_row.size() == 7 && parts->of_row[6] == -1, what + ": the parts are the run's, and a missing file is in none" + wrong);
        Check(cyxwiz::TrainSoundsOfTable(config, name, *index) == train, what + ": and those of its Train rows are measured");
    };
    const std::string free = cyxwiz::SoundPartsKey(config, name, "take");
    expect("rows drawn freely");
    config.dataset_roles.policy.group_column = "speaker";
    Check(cyxwiz::SoundPartsKey(config, name, "take") != free, "a column kept together changes the parts");
    expect("speakers kept together");
    const auto grouped = cyxwiz::PartsOfSounds(config, name, *index);
    Check(grouped && grouped->values.size() == 3, "no recording is in two parts then");

    // What Measure says: on the run's Train rows, without the file that is not there.
    const auto& entry = *index->recordings;
    const auto train = cyxwiz::TrainSoundsOfTable(config, name, *index);
    const auto stats = cyxwiz::MeasureFeaturesOn(entry, Mel(12), [&] { return cyxwiz::TrainSoundsOfTable(config, name, *index); }, {}, [] { return false; });
    Check(stats.error.empty() && stats.mean.size() == 12 && stats.measured_on == train.size() && stats.usable == 6,
          "measured on the recordings of the Train rows: " + std::to_string(stats.measured_on) + " " + stats.error);
    config.dataset_roles.policy.group_column = "nobody";
    Check(!cyxwiz::PartsOfSounds(config, name, *index), "a split that cannot be made gives no parts");
    const auto refused = cyxwiz::MeasureFeaturesOn(entry, Mel(12), [&] { return cyxwiz::TrainSoundsOfTable(config, name, *index); }, {}, [] { return false; });
    Check(Has(refused.error, "'nobody'") && refused.mean.empty(), "and Measure says why: " + refused.error);
    config.dataset_roles.policy.group_column.clear();

    config.training_data_needs_pipeline_run = true;
    Check(!cyxwiz::PartsOfSounds(config, name, *index) && cyxwiz::SoundPartsKey(config, name, "take") != free,
          "rows made by steps before the Data Split are in no part yet");
    sp::Input in;
    in.index = index;
    in.sample_rate = 8000;
    in.sets_listed = true;
    in.features = {true, "Mel Spectrogram", 12, true, 60.0, 4000.0, true, "same", true, false};
    const sp::View view = sp::Build(in);
    Check(!view.can_measure && Has(view.measure_reason, "before the Data Split") && view.can_use, "so they are not measured here: " + view.measure_reason);
    const sp::Finding* copy = FindingOf(view, "copy");
    Check(copy && copy->count == 1 && !copy->fix, "a copy is found, and no step behind the pin leaves it out");
    registry.UnloadDataset(name);
}

void TestSpokenDigits() {
    std::printf("examples/datasets/spoken_digits\n");
    const fs::path folder = fs::path(__FILE__).parent_path().parent_path().parent_path() / "examples/datasets/spoken_digits";
    const Entry entry = Load(folder, folder / "utterances.csv", "speaker");
    sp::Input in;
    in.index = cyxwiz::BuildSoundIndex(entry);
    in.sample_rate = 8000;
    in.sets_listed = true;
    const sp::View view = sp::Build(in);
    for (const sp::Tile& tile : view.tiles) std::printf("  %s: %s | %s\n", tile.label.c_str(), tile.value.c_str(), tile.note.c_str());
    for (const sp::GroupRow& row : view.groups)
        std::printf("  %s  %s  %s  %s\n", row.name.c_str(), row.count.c_str(), row.level.c_str(), row.length.c_str());
    for (const sp::Finding& finding : view.findings) std::printf("  %s\n", finding.text.c_str());
    Check(TileText(view, "Recordings") == "400 | 10 classes, 40 each", "400 recordings of 10 classes");
    Check(TileText(view, "Total length") == "3 min 13 s | 0.19 s to 1.31 s, mean 0.48 s", TileText(view, "Total length"));
    Check(TileText(view, "Format") == "8 kHz | one channel, all the same", TileText(view, "Format"));
    Check(TileText(view, "Cannot be read") == "0 | every file opens", "every file opens");
    Check(TileText(view, "To look at") == "158 | quiet or long silence", TileText(view, "To look at"));
    Check(view.categories.size() == 3 && view.categories[1] == "speaker" && view.category == 1 && view.groups.size() == 4,
          "by speaker first");
    const auto row = [&](size_t i, const char* name, const char* level, const char* length) {
        const sp::GroupRow& g = view.groups[i];
        Check(g.name == name && g.count == "100" && g.level == level && g.length == length, g.name + " " + g.level + " " + g.length);
    };
    row(0, "george", "-24.1 dB", "0.52 s");
    row(1, "jackson", "-22.0 dB", "0.51 s");
    row(2, "lucas", "-24.9 dB", "0.58 s");
    row(3, "theo", "-44.3 dB", "0.33 s");
    Check(view.balance == "Balanced.", "balanced");
    const sp::Finding* quiet = FindingOf(view, "quiet");
    Check(quiet && Has(quiet->text, "100 are very quiet, and all are of speaker theo: about 2"), quiet ? quiet->text : "no finding");
    Check(quiet && quiet->count == 100 && quiet->fix, "a step of Prepare can help with them");
    const sp::Finding* silence = FindingOf(view, "long_silence");
    Check(silence && Has(silence->text, "58 have silence in more than 30 % of their length, 48 of them of speaker lucas"),
          silence ? silence->text : "no finding");
    Check(Total(view.lengths) == 400 && Total(view.levels) == 400 && Total(view.silences) == 400, "every recording is in the histograms");
    in.by = "class";
    Check(sp::Build(in).groups.size() == 10 && sp::Build(in).category == 0, "or by class");

    // As the example's graph has it: 40 bands, the parts drawn over all speakers.
    const auto stats =
        cyxwiz::MeasureSoundFeatures(Load(folder, folder / "utterances.csv"), Mel(40), {}, {}, [] { return false; });
    Check(stats.error.empty() && stats.mean.size() == 40 && stats.measured_on == 320 && stats.usable == 400,
          "40 bands on the 320 training recordings " + stats.error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_sound_profile")) return 1;
    const fs::path project = fs::temp_directory_path() / "cyxwiz_sound_profile_test";
    std::error_code ec;
    fs::remove_all(project, ec);
    cyxwiz::SetProjectCacheRoot(project);
    try {
        TestHistogram();
        TestSmallSets(project);
        TestBands(project);
        TestTable(project);
        TestSpokenDigits();
    } catch (const std::exception& e) {
        Check(false, std::string("unexpected: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot("");
    fs::remove_all(project, ec);
    std::printf(failures == 0 ? "[PASS] sound profile\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
