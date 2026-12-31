// The audio manifest (audio_manifest.h): what an audio Data Input holds,
// decided once when it is applied. Recordings that cannot be used are rows with
// a reason, in no split and no batch; silence is used; the split is the same on
// every scan; both label layouts give the classes one order; training refuses
// files that changed since, naming the change; a second load decodes nothing.
// A labels CSV's group column (a speaker) keeps its rows in one part through
// the batcher, Compile and the recipe; a set without one keeps its fingerprint.
// A tab-separated labels CSV keeps an empty first or last cell in its column.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "audio_graph_test_util.h"
#include "oracle/oracle_test.h"
#include "algorithms/sequential_mono_reader.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_clip_list.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/path_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/gui/loaders/audio_loader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using cyxwiz::AudioDatasetBatcher;
using cyxwiz::BatcherPhase;
using cyxwiz::test::kFlac;
using cyxwiz::test::kWav;
using cyxwiz::test::Tone;
using cyxwiz::test::WriteAudio;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

std::string ThrownBy(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

Entry Load(const fs::path& folder, const fs::path& csv = {}, int rate = 8000) {
    Entry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = csv.empty();
    entry.csv_path = csv;
    entry.target_sr = rate;
    entry.max_duration = 0.25f;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

cyxwiz::AudioPreprocessingConfig SmallSpectrogram() {
    cyxwiz::AudioPreprocessingConfig config;
    config.has_feature_node = true;
    config.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    config.spec.n_fft = 64;
    config.spec.hop_length = 32;
    return config;
}

std::unique_ptr<AudioDatasetBatcher> Batcher(const Entry& entry, int batch_size = 2,
                                             const cyxwiz::SampleSplitSettings& split = {1.0f, 0.0f, 0.0f, false, 23}) {
    auto batcher = std::make_unique<AudioDatasetBatcher>(entry, SmallSpectrogram(), batch_size, split, false, 1);
    batcher->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    return batcher;
}

const cyxwiz::AudioManifestRow* RowOf(const Entry& entry, const std::string& path) {
    for (const auto& row : entry.manifest->rows)
        if (row.path == path) return &row;
    return nullptr;
}

void TestUnusableRecordings(const fs::path& root) {
    std::cout << "recordings that cannot be used\n";
    const fs::path folder = root / "unusable";
    WriteAudio(folder / "a" / "good.wav", kWav, 8000, Tone(2000, 440.0, 8000));
    WriteAudio(folder / "a" / "absurd.flac", kFlac, 8000, Tone(2000, 440.0, 8000));
    cyxwiz::test::ClaimFrames(folder / "a" / "absurd.flac", (uint64_t{1} << 36) - 1);
    std::ofstream(folder / "a" / "corrupt.wav") << "RIFF this is not a wave file at all";
    std::ofstream(folder / "a" / "empty.wav");
    WriteAudio(folder / "b" / "good1.flac", kFlac, 11025, Tone(3000, 500.0, 11025));
    WriteAudio(folder / "b" / "good2.wav", kWav, 8000, Tone(900, 600.0, 8000));
    std::ofstream(folder / "b" / "phone.m4a") << "not decoded";
    std::vector<float> broken = Tone(2000, 440.0, 8000);
    broken[700] = std::numeric_limits<float>::quiet_NaN();
    WriteAudio(folder / "b" / "nan.wav", SF_FORMAT_WAV | SF_FORMAT_FLOAT, 8000, broken);
    WriteAudio(folder / "b" / "silent.wav", kWav, 8000, std::vector<float>(2000, 0.0f));

    const Entry entry = Load(folder);
    for (const auto& [path, reason] : {std::pair{"a/absurd.flac", "its header says 68719476735 frames, it holds 2000"},
                                       {"a/corrupt.wav", "cannot be opened as audio"},
                                       {"a/empty.wav", "empty (0 bytes)"},
                                       {"b/phone.m4a", "M4A files are not read"},
                                       {"b/nan.wav", "not finite"}}) {
        const auto* row = RowOf(entry, path);
        Check(row && !row->Usable() && Has(row->unusable, reason),
              std::string(path) + " is an unusable row: " + (row ? row->unusable : std::string("no row")));
    }
    const auto* silent = RowOf(entry, "b/silent.wav");
    Check(silent && silent->Usable() && silent->rms == 0.0, "a silent recording is usable, its level known");
    const auto* good = RowOf(entry, "b/good1.flac");
    Check(good && good->Usable() && good->sample_rate == 11025 && good->channels == 1 && good->frames == 3000 &&
              good->label == 1 && std::abs(good->rms - 0.4 / std::sqrt(2.0)) < 0.01 &&
              std::abs(good->Seconds() - 3000.0 / 11025.0) < 1e-9,
          "a usable row has its rate, channels, frames, level, length and label");
    Check(entry.num_samples == 4 && entry.num_classes == 2 && entry.manifest->rows.size() == 9,
          "4 usable recordings of 9 rows in 2 classes (" + std::to_string(entry.num_samples) + " of " +
              std::to_string(entry.manifest->rows.size()) + ")");

    // Every batch is full and holds usable rows only; the silent one is among them.
    auto batcher = Batcher(entry);
    std::set<std::string> served;
    std::vector<size_t> sizes;
    while (!batcher->IsEpochComplete()) {
        const auto batch = batcher->GetNextBatch();
        sizes.push_back(batch.size);
        for (const int64_t row : batch.row_ids) served.insert(entry.manifest->rows[static_cast<size_t>(row)].path);
    }
    Check(sizes == std::vector<size_t>({2, 2}) &&
              served == std::set<std::string>({"a/good.wav", "b/good1.flac", "b/good2.wav", "b/silent.wav"}),
          "an epoch is the usable recordings in full batches; a row id is the manifest's row");
    const std::string picked = ThrownBy([&] { (void)batcher->GetSourceSamples({1}); });
    Check(Has(picked, "corrupt.wav") && Has(picked, "cannot be opened"), "an unusable row asked for by number is refused: " + picked);

    // A rate that cannot be brought to the Data Input's is a reason too, for the
    // rate asked: the kept check holds the file's own facts.
    const fs::path rates = root / "rates";
    WriteAudio(rates / "a" / "0.wav", kWav, 8000, Tone(1000, 300.0, 8000));
    WriteAudio(rates / "a" / "1.wav", kWav, 10007, Tone(1000, 300.0, 10007));
    const Entry at_8000 = Load(rates), at_10007 = Load(rates, {}, 10007);
    Check(RowOf(at_8000, "a/0.wav")->Usable() && Has(RowOf(at_8000, "a/1.wav")->unusable, "needs a filter") &&
              !RowOf(at_10007, "a/0.wav")->Usable() && RowOf(at_10007, "a/1.wav")->Usable(),
          "10007 Hz is unusable at 8000 Hz and usable at its own rate: " + RowOf(at_8000, "a/1.wav")->unusable);

    const fs::path none = root / "none";
    fs::create_directories(none / "a");
    std::ofstream(none / "a" / "x.wav") << "nothing";
    const std::string refused = ThrownBy([&] { Load(none); });
    Check(Has(refused, "none of the 1 recordings") && Has(refused, "cannot be opened"), "no usable recording is refused: " + refused);
}

void TestChangedFiles(const fs::path& root) {
    std::cout << "files that changed after they were loaded\n";
    const fs::path folder = root / "changed";
    for (const char* name : {"b", "c"})
        for (int i = 0; i < 3; ++i) WriteAudio(folder / name / (std::to_string(i) + ".wav"), kWav, 8000, Tone(1500, 300.0 + 90 * i, 8000));
    const Entry entry = Load(folder);
    Check(cyxwiz::AudioManifestChange(entry).empty() && Batcher(entry)->GetNumSamples() == 6, "unchanged files train");

    const auto refused = [&](const std::string& what, const std::string& named) {
        const std::string why = ThrownBy([&] { Batcher(entry); });
        Check(Has(why, named) && Has(why, "select Apply"), what + " is refused: " + why);
    };
    // The labels past the model's outputs used to reach a batch (or train as zero rows).
    WriteAudio(folder / "d" / "0.wav", kWav, 8000, Tone(1500, 900.0, 8000));
    refused("a class folder added", "the class 'd' was added");
    // Through the Engine's recipe, as Train and Run Test start.
    cyxwiz::TrainingConfiguration config;
    config.audio_preprocessing = SmallSpectrogram();
    std::string error;
    const auto executor = cyxwiz::AudioTrainingRecipe(entry).make(config, 2, error);
    Check(!executor && Has(error, "the class 'd' was added"), "training does not start: " + error);
    fs::remove_all(folder / "d");

    WriteAudio(folder / "b" / "9.wav", kWav, 8000, Tone(1500, 900.0, 8000));
    refused("a recording added", "'b/9.wav' was added");
    fs::remove(folder / "b" / "9.wav");
    WriteAudio(folder / "b" / "1.wav", kWav, 8000, Tone(1700, 900.0, 8000));
    refused("a recording written again", "'b/1.wav' was changed");
    const Entry again = Load(folder);
    Check(again.manifest->fingerprint != entry.manifest->fingerprint && Batcher(again)->GetNumSamples() == 6,
          "loading again takes the new files");
    fs::remove(folder / "c" / "2.wav");
    const std::string removed = ThrownBy([&] { Batcher(again); });
    Check(Has(removed, "'c/2.wav' was removed"), "a recording removed is refused: " + removed);

    const fs::path csv = root / "changed.csv";
    std::ofstream(csv) << "file,label\nb/0.wav,x\nb/2.wav,y\n";
    const Entry labelled = Load(folder, csv);
    std::ofstream(csv) << "file,label\nb/0.wav,y\nb/2.wav,x\n";
    const std::string label = ThrownBy([&] { Batcher(labelled); });
    Check(Has(label, "'b/0.wav' has another label"), "a label changed in the CSV is refused: " + label);

    Entry unloaded = entry;
    unloaded.manifest.reset();
    Check(Has(ThrownBy([&] { Batcher(unloaded); }), "not loaded"), "an entry that was never loaded is refused");
}

void TestOneOrder(const fs::path& root) {
    std::cout << "the same split and classes on every scan and layout\n";
    const fs::path folder = root / "order";
    std::vector<std::string> rows;
    for (const char* name : {"2", "10", "1"})
        for (int i = 0; i < 8; ++i) {
            const std::string file = std::string(name) + "/" + std::to_string(i) + ".wav";
            WriteAudio(folder / cyxwiz::PathFromText(file), kWav, 8000, Tone(1000, 200.0 + 40 * i, 8000));
            rows.push_back(file + "," + name);
        }
    const cyxwiz::SampleSplitSettings split{0.5f, 0.25f, 0.25f, true, 7};
    const Entry first = Load(folder), second = Load(folder);
    const auto one = Batcher(first, 2, split), two = Batcher(second, 2, split);
    bool same = first.manifest->fingerprint == second.manifest->fingerprint;
    for (const auto phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test})
        same = same && !one->Part(phase).empty() && one->Part(phase) == two->Part(phase);
    Check(same, "two scans give the same fingerprint, Train, Validation and Test rows");

    const std::vector<std::string> classes = {"1", "2", "10"};
    Check(first.class_names == classes, "class folders: 1, 2, 10");
    const auto write_csv = [&](const fs::path& csv) {
        std::ofstream out(csv);
        out << "file,label\n";
        for (const auto& row : rows) out << row << "\n";
    };
    write_csv(root / "order.csv");
    const Entry listed = Load(folder, root / "order.csv");
    std::reverse(rows.begin(), rows.end());
    write_csv(root / "reversed.csv");
    const Entry reversed = Load(folder, root / "reversed.csv");
    Check(listed.class_names == classes && reversed.class_names == classes,
          "a labels CSV gives the classes that order too, whatever its rows' order");
    Check(listed.manifest->rows.front().path == "2/0.wav" && reversed.manifest->rows.front().path == "1/7.wav",
          "its rows keep the CSV's order");
    bool labels = true;
    for (const auto& row : reversed.manifest->rows) labels = labels && row.label == RowOf(first, row.path)->label;
    Check(labels, "a recording's class index is the same in both layouts");
}

void TestCsvRows(const fs::path& root) {
    std::cout << "labels CSV rows without a recording\n";
    const fs::path folder = root / "csv";
    WriteAudio(folder / "0.wav", kWav, 8000, Tone(1000, 300.0, 8000));
    const fs::path csv = root / "rows.csv";
    std::ofstream(csv) << "file,label\n0.wav,x\ngone.wav,only_here\n0.wav\n,x\n";
    const Entry entry = Load(folder, csv);
    const auto& rows = entry.manifest->rows;
    Check(rows.size() == 4 && rows[0].Usable() && Has(rows[1].unusable, "not in the audio folder") && rows[1].path == "gone.wav" &&
              Has(rows[2].unusable, "no label") && Has(rows[3].unusable, "no file name") && Has(rows[3].path, "line 5"),
          "a missing file, a row without a label and one without a name are unusable rows with their reason");
    Check(entry.class_names == std::vector<std::string>{"x"} && entry.num_samples == 1,
          "a label only a missing file has is not a class");
}

// Only the line end comes off a line: an empty first cell of a tab-separated
// labels CSV keeps the other cells in their columns (a whole-line trim read
// the file name from the notes column and the label from the file's).
void TestTabCells(const fs::path& root) {
    std::cout << "a tab-separated labels CSV with empty cells at the ends of its lines\n";
    const fs::path folder = root / "tabs";
    WriteAudio(folder / "0.wav", kWav, 8000, Tone(1000, 300.0, 8000));
    WriteAudio(folder / "1.wav", kWav, 8000, Tone(1200, 300.0, 8000));
    const fs::path tsv = root / "tabs.tsv";
    std::ofstream(tsv, std::ios::binary) << "notes\tfile\tlabel\r\n\t0.wav\tx\r\n\r\n\t\t\r\nloud\t1.wav\ty\t\r\n";
    const Entry entry = Load(folder, tsv);
    const auto& rows = entry.manifest->rows;
    const auto* first = RowOf(entry, "0.wav");
    Check(rows.size() == 2 && first && first->Usable() && entry.class_names == std::vector<std::string>{"x", "y"},
          "an empty first cell keeps the file and label in their columns; blank lines and tabs alone are skipped (" +
              std::to_string(rows.size()) + " rows)");
}

void TestKeptCheck(const fs::path& root) {
    std::cout << "the check is kept in the project's cache\n";
    const fs::path folder = root / "kept";
    for (int i = 0; i < 40; ++i)
        WriteAudio(folder / (i % 2 ? "a" : "b") / (std::to_string(i) + ".wav"), kWav, 8000, Tone(800, 300.0, 8000));
    size_t calls = 0;
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = 8000;
    const std::string stopped = ThrownBy([&] { cyxwiz::LoadAudioManifest(entry, [](size_t, size_t) { return false; }); });
    Check(Has(stopped, "stopped") && !entry.manifest, "a load can be stopped (" + stopped + ")");
    const auto start_cache = cyxwiz::ProjectCacheDir("audio");
    const auto other = root / "other";
    cyxwiz::LoadAudioManifest(entry, [&](size_t done, size_t total) {
        ++calls;
        cyxwiz::SetProjectCacheRoot(other);
        return done <= total;
    });
    const fs::path kept = start_cache / (entry.manifest->fingerprint + ".cyxaudio");
    Check(!fs::exists(other / "cache"), "switching projects during a scan leaves the new project untouched");
    cyxwiz::SetProjectCacheRoot(root / "project");
    Check(calls > 0 && fs::exists(kept) && kept.parent_path() == root / "project" / "cache" / "audio",
          "the first load checks the files and keeps what it found");
    calls = 0;
    Entry again = entry;
    cyxwiz::LoadAudioManifest(again, [&](size_t, size_t) { return ++calls > 0; });
    Check(calls == 0 && again.num_samples == 40 && again.manifest->rows[7].rms == entry.manifest->rows[7].rms &&
              again.manifest->rows[7].frames == 800,
          "the second decodes none of them");
    // The first row parses but is wrong. The next row fails mid-read.
    // No partially restored data may leak into the fallback decode.
    auto partial = nlohmann::json::parse(std::ifstream(kept));
    partial["rows"][0][4] = "stale error";
    partial["rows"][1][0] = "invalid rate";
    std::ofstream(kept) << partial;
    cyxwiz::LoadAudioManifest(again, [&](size_t, size_t) { return ++calls > 0; });
    Check(calls > 0 && again.num_samples == 40 && again.manifest->rows.size() == 40 &&
              again.manifest->rows[0].Usable(), "partial cached facts are discarded before decoding");
    calls = 0;
    std::ofstream(kept) << "{ broken";
    cyxwiz::LoadAudioManifest(again, [&](size_t, size_t) { return ++calls > 0; });
    Check(calls > 0 && again.num_samples == 40, "a kept check that cannot be read is made again");

    // Another program has one file during an Apply: the next one looks at it again, and at no other.
    fs::remove(kept);
    size_t looked = 0;
    std::mutex mutex;
    bool held = true;
    const auto check = [&](const std::string& path, const fs::path& file) {
        const std::lock_guard<std::mutex> lock(mutex);
        ++looked;
        if (!held || path != "a/7.wav") return cyxwiz::AudioProcessing::CheckAudio(file);
        cyxwiz::AudioFileFacts facts;
        facts.error_message = std::string(cyxwiz::audio::kNotOpened) + " (System error.)";
        return facts;
    };
    cyxwiz::PreparedAudioSpec spec;
    spec.sample_rate = 8000;
    const auto key = [&] { return cyxwiz::PreparedAudioSetKey(again, spec, "cpu"); };
    const std::string whole = key();
    cyxwiz::LoadAudioManifest(again, {}, check);
    Check(looked == 40 && again.num_samples == 39 && key() != whole, "a file that does not open is left out, of the prepared set's name too");
    looked = 0;
    cyxwiz::LoadAudioManifest(again, {}, check);
    Check(looked == 1 && again.num_samples == 39, "the next Apply looks at that file alone (" + std::to_string(looked) + ")");
    held = false;
    looked = 0;
    cyxwiz::LoadAudioManifest(again, {}, check);
    Check(looked == 1 && again.num_samples == 40 && key() == whole, "it opens now, and is a recording like the others");
    looked = 0;
    cyxwiz::LoadAudioManifest(again, {}, check);
    Check(looked == 0 && again.num_samples == 40, "which is kept");
}

// A labels CSV with a group column (TOFIX251 251.11): 4 speakers x 3 classes x
// 4 takes, the spoken digits' layout. Every speaker's rows in one part, by
// the batcher, Compile and the recipe; the same parts whatever the CSV's row
// order; a set without the column keeps the fingerprint it always had.
void TestGroups(const fs::path& root) {
    std::cout << "a group column keeps its rows in one part\n";
    namespace ag = cyxwiz::test::audio_graph;
    const fs::path folder = root / "groups";
    const std::vector<std::string> speakers = {"george", "jackson", "lucas", "theo"};
    std::vector<std::string> lines;
    for (int c = 0; c < 3; ++c)
        for (const auto& speaker : speakers)
            for (int take = 0; take < 4; ++take) {
                const std::string file = std::to_string(c) + "_" + speaker + "_" + std::to_string(take) + ".wav";
                WriteAudio(folder / file, kWav, 8000, Tone(1000, 250.0 + 400.0 * c + 9.0 * take + static_cast<double>(speaker.size()), 8000));
                lines.push_back(file + "," + std::to_string(c) + "," + speaker);
            }
    const auto write_csv = [](const fs::path& csv, const std::vector<std::string>& rows) {
        std::ofstream out(csv);
        out << "file,label,speaker\n";
        for (const auto& row : rows) out << row << "\n";
    };
    const auto load = [&](const fs::path& csv, const std::string& group) {
        Entry entry;
        entry.folder_path = folder;
        entry.labeled_subdirs = false;
        entry.csv_path = csv;
        entry.group_col = group;
        entry.target_sr = 8000;
        entry.max_duration = 0.25f;
        cyxwiz::LoadAudioManifest(entry);
        return entry;
    };
    const auto speaker_of = [&](const std::string& path) { return path.substr(2, path.rfind('_') - 2); };
    write_csv(root / "groups.csv", lines);

    // Without the column: the text the fingerprint always hashed.
    const Entry plain = load(root / "groups.csv", "");
    {
        const auto list = cyxwiz::ListAudioClips(plain);
        std::string text = "audio_manifest_v1\n";
        for (const auto& name : list.class_names) text += "class|" + name + '\n';
        for (const auto& clip : list.clips)
            text += clip.name + '|' + std::to_string(clip.label) + '|' + std::to_string(clip.bytes) + '|' +
                    std::to_string(clip.modified) + '|' + clip.unusable + '\n';
        cyxwiz::Sha256Hasher hasher;
        std::string digest, error;
        Check(hasher.Update(text, error) && hasher.Finish(digest, error) && plain.manifest->fingerprint == digest &&
                  plain.manifest->group_column.empty() && plain.manifest->Groups().empty(),
              "without a group column the fingerprint is the one sets always had (their kept checks and prepared "
              "sets stay)");
    }

    const Entry grouped = load(root / "groups.csv", "speaker");
    Check(grouped.manifest->group_column == "speaker" && grouped.manifest->group_names == speakers &&
              grouped.manifest->fingerprint != plain.manifest->fingerprint && grouped.num_samples == 48,
          "the group column's values, by name; the column is part of the fingerprint");

    // The batcher's parts: no speaker in two; the CSV reversed gives each file its part.
    const cyxwiz::SampleSplitSettings split{0.5f, 0.25f, 0.25f, true, 7};
    const auto parts_of = [&](const Entry& entry) {
        const auto batcher = Batcher(entry, 2, split);
        std::map<std::string, int> part;
        int p = 0;
        for (const auto phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
            for (const size_t row : batcher->Part(phase)) part[entry.manifest->rows[row].path] = p;
            ++p;
        }
        return part;
    };
    const auto parts = parts_of(grouped);
    std::map<std::string, std::set<int>> parts_of_speaker;
    std::array<size_t, 3> rows_in{};
    for (const auto& [path, part] : parts) {
        parts_of_speaker[speaker_of(path)].insert(part);
        ++rows_in[static_cast<size_t>(part)];
    }
    bool whole = parts.size() == 48;
    for (const auto& [speaker, in] : parts_of_speaker) whole = whole && in.size() == 1;
    Check(whole && rows_in == std::array<size_t, 3>{24, 12, 12},
          "every speaker in one part: 24 / 12 / 12 recordings, two speakers in Train");
    std::map<std::string, std::set<int>> mixed;
    for (const auto& [path, part] : parts_of(plain)) mixed[speaker_of(path)].insert(part);
    Check(std::any_of(mixed.begin(), mixed.end(), [](const auto& s) { return s.second.size() > 1; }),
          "without the column the same split puts a speaker in several parts");
    std::vector<std::string> reversed(lines.rbegin(), lines.rend());
    write_csv(root / "groups_reversed.csv", reversed);
    Check(parts_of(load(root / "groups_reversed.csv", "speaker")) == parts,
          "the CSV's rows in another order: every recording in the same part");

    // Empty cells, a column not in the header, a group changed since Apply.
    auto holes = lines;
    holes[5] = holes[5].substr(0, holes[5].rfind(',') + 1);
    write_csv(root / "groups_holes.csv", holes);
    const Entry with_hole = load(root / "groups_holes.csv", "speaker");
    Check(Has(with_hole.manifest->rows[5].unusable, "gives no speaker") && with_hole.num_samples == 47,
          "a row without a speaker cannot be used: " + with_hole.manifest->rows[5].unusable);
    // The same file twice: with the same cells the later row is left out;
    // with the same label and another speaker the CSV is refused, naming both.
    auto twice = lines;
    twice.push_back(lines[0]);
    write_csv(root / "groups_twice.csv", twice);
    const Entry listed_twice = load(root / "groups_twice.csv", "speaker");
    Check(Has(listed_twice.manifest->rows.back().unusable, "listed again on line 50; its first row (line 2) is used") &&
              listed_twice.num_samples == 48,
          "a file listed again with the same label and speaker: " + listed_twice.manifest->rows.back().unusable);
    twice.back() = "0_george_0.wav,0,theo";
    write_csv(root / "groups_twice.csv", twice);
    const std::string two_speakers = ThrownBy([&] { load(root / "groups_twice.csv", "speaker"); });
    Check(Has(two_speakers, "1 row(s) give a file another value than its first row") &&
              Has(two_speakers, "'0_george_0.wav' (speaker on line 2: george, on line 50: theo)"),
          "a file given two speakers is refused: " + two_speakers);
    const std::string missing = ThrownBy([&] { load(root / "groups.csv", "voice"); });
    Check(Has(missing, "the group column 'voice' is not in the header"), "a group column not in the CSV: " + missing);
    auto moved = lines;
    moved[0] = moved[0].substr(0, moved[0].rfind(',') + 1) + "theo";
    write_csv(root / "groups_moved.csv", lines);
    const Entry before_move = load(root / "groups_moved.csv", "speaker");
    write_csv(root / "groups_moved.csv", moved);
    const std::string changed = ThrownBy([&] { Batcher(before_move); });
    Check(Has(changed, "'0_george_0.wav' has another speaker"), "a speaker changed in the CSV is refused: " + changed);

    // Compile: the split keeps 'speaker' whole, says so and how close the shares are.
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterAudioDataset("manifest_groups", grouped);
    const auto graph = [](const std::string& train, const std::string& val, const std::string& test) {
        auto g = ag::AudioGraph("manifest_groups", {{ag::T::LSTM, {{"hidden_size", "4"}}}, {ag::T::Dense, ag::kScores}});
        for (auto& node : g.nodes)
            if (node.type == ag::T::DataSplit) {
                node.parameters["train_ratio"] = train;
                node.parameters["val_ratio"] = val;
                node.parameters["test_ratio"] = test;
                node.parameters["seed"] = "7";
                node.parameters["stratified"] = "true";
            }
        return g;
    };
    const auto messages = [](const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level) {
        std::string text;
        for (const auto& issue : config.issues)
            if (issue.level == level) text += issue.message + "; ";
        return text;
    };
    const auto even = ag::Compile(graph("0.5", "0.25", "0.25"));
    const auto& policy = even.dataset_roles.policy;
    Check(ag::ErrorsOf(even).empty() && policy.group_column == "speaker" && !policy.stratified &&
              even.dataset_roles.manifest.group_column == "speaker" && !even.dataset_roles.manifest.stratified,
          "Compile keeps 'speaker' whole, not by class: " + ag::ErrorsOf(even));
    const std::string info = messages(even, cyxwiz::IssueLevel::Info);
    Check(Has(info, "Audio: 24 train · 12 validation · 12 test clips, each value of 'speaker' in one part (4 values, "
                    "seed 7). Not by class"),
          "and says so: " + info);
    Check(!Has(messages(even, cyxwiz::IssueLevel::Warning), "Keeping 'speaker' together"),
          "shares as asked: no warning");
    const auto uneven = ag::Compile(graph("0.8", "0.1", "0.1"));
    const std::string warning = messages(uneven, cyxwiz::IssueLevel::Warning);
    Check(ag::ErrorsOf(uneven).empty() &&
              Has(warning, "Keeping 'speaker' together gives 50 / 25 / 25 % of the rows (asked 80 / 10 / 10), with 4 "
                           "values kept whole"),
          "four speakers at 0.8 / 0.1 / 0.1: every part has one, the shares are off and said: " + warning);

    std::vector<std::string> two;
    for (const auto& line : lines)
        if (Has(line, "george") || Has(line, "jackson")) two.push_back(line);
    write_csv(root / "groups_two.csv", two);
    registry.RegisterAudioDataset("manifest_groups", load(root / "groups_two.csv", "speaker"));
    const std::string refused = ag::ErrorsOf(ag::Compile(graph("0.5", "0.25", "0.25")));
    Check(Has(refused, "Keeping 'speaker' together: 3 parts need 3 groups; 'speaker' has 2 values among the usable rows"),
          "two speakers for three parts is refused: " + refused);
    const std::string two_parts = ag::ErrorsOf(ag::Compile(graph("0.5", "0", "0.5")));
    Check(!Has(two_parts, "Keeping 'speaker'"), "two speakers for two parts compile: " + two_parts);

    // The recipe: the run's split is the entry's groups, and Run Test refuses
    // a Data Input that keeps others than the model's split kept.
    cyxwiz::TrainingConfiguration config;
    config.audio_preprocessing = SmallSpectrogram();
    config.stratified = true;
    std::string error;
    const auto executor = cyxwiz::AudioTrainingRecipe(grouped).make(config, 2, error);
    Check(executor && executor->GetConfig().dataset_roles.policy.group_column == "speaker" &&
              executor->GetConfig().dataset_roles.manifest.group_column == "speaker",
          "a run of the grouped set splits by 'speaker': " + error);
    cyxwiz::TrainingConfiguration kept = executor ? executor->GetConfig() : config;
    const cyxwiz::CheckpointDataSplit recorded = cyxwiz::RecordedDataSplit(kept);
    Check(recorded.known && recorded.group_column == "speaker" && !recorded.stratified,
          "its checkpoints record 'speaker', and that the split was not by class");
    const std::string run_test = ThrownBy([&] {
        (void)cyxwiz::AudioTrainingRecipe(plain).make_test(kept, 2, nullptr, [] { return false; });
    });
    Check(Has(run_test, "kept each 'speaker' in one part") && Has(run_test, "has no group column"),
          "Run Test on the set without its groups is refused: " + run_test);
    // A split without a test part says that, not a group change.
    cyxwiz::TrainingConfiguration no_test = kept;
    no_test.train_ratio = 0.8f;
    no_test.val_ratio = 0.2f;
    no_test.test_ratio = 0.0f;
    no_test.dataset_roles.policy.group_column.clear();
    const std::string no_part = ThrownBy([&] {
        (void)cyxwiz::AudioTrainingRecipe(grouped).make_test(no_test, 2, nullptr, [] { return false; });
    });
    Check(Has(no_part, "no test clips: the Data Split's Test ratio is 0") && !Has(no_part, "group column"),
          "Run Test with a Test ratio of 0 names that: " + no_part);
    registry.UnregisterAudioDataset("manifest_groups");
}

// What the Data Input dialog shows after Apply.
void TestApply(const fs::path& root) {
    std::cout << "Apply counts what it leaves out\n";
    cyxwiz::loaders::ApplyContext ctx;
    ctx.dataset_name = "manifest_apply";
    ctx.source_path = cyxwiz::PathText(root / "unusable");
    ctx.audio_labeled_subdirs = true;
    ctx.audio_target_sr = 8000;
    ctx.audio_max_duration = 0.25f;
    cyxwiz::loaders::AudioLoader loader;
    const auto state = std::make_shared<cyxwiz::loaders::AsyncLoadState>();
    loader.LaunchAsyncLoad(ctx, state);
    for (int i = 0; i < 600 && !state->done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Check(state->done.load() && state->success && state->rows == 4 &&
              state->message == "Loaded unusable (4 audio files, 2 classes; 5 more cannot be used and are left out)",
          "the status line: " + state->message);
    const auto unusable = std::find_if(state->audit_issues.begin(), state->audit_issues.end(),
                                       [](const auto& issue) { return issue.code == "unusable_audio_files"; });
    Check(unusable != state->audit_issues.end() && Has(unusable->message, "5 of 9 recordings cannot be used") &&
              std::count(unusable->examples.begin(), unusable->examples.end(),
                         "a/empty.wav (the file is empty (0 bytes))") == 1,
          "the Audit tab names them: " +
              (unusable == state->audit_issues.end() ? std::string("no issue") : unusable->message));
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto entry = registry.CopyAudioDatasetEntry("manifest_apply");
    Check(entry && entry->manifest && Batcher(*entry)->GetNumSamples() == 4, "and the registered dataset trains");

    // A folder of noises: recordings beside each other and in folders, no labels.
    for (const char* name : {"rain.wav", "street/far.wav", "street/near.wav"})
        WriteAudio(root / "noises" / name, kWav, 8000, Tone(800, 300.0, 8000));
    ctx.dataset_name = "manifest_unlabeled";
    ctx.source_path = cyxwiz::PathText(root / "noises");
    ctx.audio_labeled_subdirs = false;
    std::string error;
    Check(!loader.ValidateApplyContext(ctx, error) && Has(error, "set it to No labels"), "a flat folder: " + error);
    ctx.audio_unlabeled = true;
    ctx.audio_labels_csv = "left_from_before.csv";  // not read
    error.clear();
    Check(loader.ValidateApplyContext(ctx, error), "and without labels it loads: " + error);
    const auto noises = std::make_shared<cyxwiz::loaders::AsyncLoadState>();
    loader.LaunchAsyncLoad(ctx, noises);
    for (int i = 0; i < 600 && !noises->done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto unlabeled = registry.CopyAudioDatasetEntry("manifest_unlabeled");
    Check(noises->done.load() && noises->success && noises->message == "Loaded noises (3 audio files, no labels)" &&
              noises->audit_errors == 0 && unlabeled && unlabeled->Unlabeled(),
          "every recording under the folder: " + noises->message + " " + noises->audit_message);
    Check(entry && !entry->Unlabeled(), "class folders are labels");
    registry.UnregisterAudioDataset("manifest_unlabeled");

    // The same name again (the node's settings changed) with a source that
    // cannot be read: the set that was read before stays registered, for the
    // dialog to keep.
    ctx.previous_dataset_name = "manifest_apply";
    ctx.source_path = cyxwiz::PathText(root / "no such folder");
    const auto failed = std::make_shared<cyxwiz::loaders::AsyncLoadState>();
    loader.LaunchAsyncLoad(ctx, failed);
    for (int i = 0; i < 600 && !failed->done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto kept = registry.CopyAudioDatasetEntry("manifest_apply");
    Check(failed->done.load() && !failed->success && kept && entry && kept->manifest == entry->manifest,
          "a failed Apply under the same name keeps the earlier set: " + failed->message);

    // What lets Apply use the set again without reading it: the check a run
    // makes, so a run that asks for Apply always gets one that reads.
    Check(!registry.DatasetSourceChanged("manifest_apply"), "the same recordings need no second read");
    const fs::path added = root / "unusable" / "a" / "added.wav";
    WriteAudio(added, kWav, 8000, Tone(1500, 700.0, 8000));
    Check(registry.DatasetSourceChanged("manifest_apply") && Has(ThrownBy([&] { Batcher(*kept); }), "select Apply"),
          "a recording added stops a run and makes Apply read again");
    fs::remove(added);
    registry.UnregisterAudioDataset("manifest_apply");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_audio_manifest")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_manifest_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot((root / "project").string());
    try {
        TestUnusableRecordings(root);
        TestApply(root);
        TestChangedFiles(root);
        TestOneOrder(root);
        TestCsvRows(root);
        TestTabCells(root);
        TestKeptCheck(root);
        TestGroups(root);
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "FAIL: " << e.what() << '\n';
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
