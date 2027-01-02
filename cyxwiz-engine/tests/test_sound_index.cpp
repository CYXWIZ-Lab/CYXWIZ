// The index of an audio dataset (sound_index.h): what is said about a silent,
// a clipped, a copied, a broken, an empty and a very short recording, about
// other sample rates and stereo; the columns that group the recordings; what
// is kept, so a set is read once; and the 400 recordings of
// examples/datasets/spoken_digits. Then what Explore > Samples shows of them
// (sound_gallery_presentation.h).

#include "audio_file_test_util.h"
#include "data_column_test_util.h"
#include "oracle/oracle_test.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_parts.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_model.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/project_data_path.h"
#include "../src/core/sound_gallery_presentation.h"
#include "../src/core/sound_index.h"
#include "../src/core/sound_index_service.h"
#include "../src/core/sound_reader.h"

#include <arrow/api.h>
#include <cyxwiz/audio_processing.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace sg = cyxwiz::sound_gallery;
using cyxwiz::BuildSoundIndex;
using cyxwiz::SoundIndex;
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

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

Entry Load(const fs::path& folder, const fs::path& csv = {}, const std::string& group = {}) {
    Entry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = csv.empty();
    entry.csv_path = csv;
    entry.group_col = group;
    entry.target_sr = 8000;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

size_t RowOf(const SoundIndex& index, const std::string& path) {
    for (size_t r = 0; r < index.Count(); ++r)
        if (index.manifest->rows[r].path == path) return r;
    throw std::runtime_error("no row for " + path);
}

std::string Found(const SoundIndex& index, const std::string& path) {
    return cyxwiz::SoundChecksText(index.checks[RowOf(index, path)]);
}

std::string Fact(const cyxwiz::samples::Facts& facts, const std::string& name) {
    for (const auto& [what, value] : facts)
        if (what == name) return value;
    return {};
}

std::vector<float> Joined(std::vector<float> a, const std::vector<float>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void Write(const fs::path& path, const std::string& bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << bytes;
}

const std::string kUmlauts = "gr\xC3\xBC\xC3\x9F" "e_\xC3\xB6.wav";

// Two class folders with something of everything.
void WriteSet(const fs::path& set) {
    const auto tone = Tone(8000, 440.0, 8000, 0.3);
    WriteAudio(set / "a/good.wav", kWav, 8000, tone);
    WriteAudio(set / "a/copy.flac", kFlac, 8000, tone);  // the same samples in another format
    WriteAudio(set / "a/silent.wav", kWav, 8000, std::vector<float>(4000, 0.0f));
    WriteAudio(set / "a/quiet.wav", kWav, 8000, Tone(8000, 300.0, 8000, 0.005));
    auto loud = Tone(8000, 200.0, 8000, 1.6);
    for (float& v : loud) v = std::clamp(v, -1.0f, 1.0f);
    WriteAudio(set / "b/clipped.wav", kWav, 8000, loud);
    // 0.25 s of silence, 0.5 s of sound, 0.25 s of silence.
    const std::vector<float> pause(4000, 0.0f);
    WriteAudio(set / "b/pauses.wav", kWav, 16000, Joined(Joined(pause, Tone(8000, 500.0, 16000)), pause));
    WriteAudio(set / "b/short.wav", kWav, 8000, {0.2f, -0.4f, 0.1f});
    // The left channel alone: training hears half of it.
    std::vector<float> stereo;
    for (const float v : Tone(4410, 440.0, 44100, 0.8)) stereo.insert(stereo.end(), {v, 0.0f});
    WriteAudio(set / "b/stereo.wav", kWav, 44100, stereo, 2);
    WriteAudio(set / "b" / cyxwiz::PathFromText(kUmlauts), kWav, 8000, Tone(8000, 660.0, 8000));
    Write(set / "b/broken.wav", "RIFF this is no sound at all");
    Write(set / "b/empty.wav", "");
}

void TestFacts(const fs::path& set) {
    std::printf("What is said about each recording\n");
    const auto index = BuildSoundIndex(Load(set));
    Check(index->Count() == 11 && index->files_read == 11, "every file is a row, read once");
    // The two files' order is the listing's: the later one is the copy.
    const size_t good = RowOf(*index, "a/good.wav"), copy = RowOf(*index, "a/copy.flac");
    Check(index->checks[std::min(good, copy)] == 0, "a plain recording: nothing found");
    Check(cyxwiz::SoundChecksText(index->checks[std::max(good, copy)]) == "Exact copy",
          "the same sound as WAV and as FLAC is a copy: " + Found(*index, "a/good.wav") + "|" + Found(*index, "a/copy.flac"));
    Check(index->copy_of[std::max(good, copy)] == static_cast<int32_t>(std::min(good, copy)), "and says of which");
    Check(Found(*index, "a/silent.wav") == "Quiet, Long silence", "a silent recording is quiet and all silence");
    Check(!std::isfinite(index->facts[RowOf(*index, "a/silent.wav")].LevelDb()), "its level is no number");
    Check(Found(*index, "a/quiet.wav") == "Quiet", "a tone at -49 dB is quiet, and no silence");
    Check(Found(*index, "b/clipped.wav") == "Clipped", "a tone cut off at full scale is clipped");
    Check(Found(*index, "b/short.wav").empty() && index->facts[RowOf(*index, "b/short.wav")].frames == 3,
          "three samples are a recording");
    Check(Found(*index, "b/broken.wav") == "Cannot be read", "a file that is no sound cannot be read");
    Check(Has(index->Problem(RowOf(*index, "b/broken.wav")), "cannot be opened as audio"),
          "with the reason: " + index->Problem(RowOf(*index, "b/broken.wav")));
    Check(Found(*index, "b/empty.wav") == "Empty", "a file of 0 bytes is empty, not broken");

    const auto& pauses = index->facts[RowOf(*index, "b/pauses.wav")];
    Check(Found(*index, "b/pauses.wav") == "Long silence" && pauses.sample_rate == 16000, "pauses of half its length are long");
    Check(std::abs(pauses.silent_start / 16000.0 - 0.25) <= 0.01 && std::abs(pauses.silent_end / 16000.0 - 0.25) <= 0.01,
          "to 10 ms at either end");
    const auto& stereo = index->facts[RowOf(*index, "b/stereo.wav")];
    Check(stereo.channels == 2 && stereo.sample_rate == 44100 && std::abs(stereo.peak - 0.4f) < 0.001f,
          "stereo is measured as training hears it, the channels averaged");
    const auto& tone = index->facts[good];
    Check(std::abs(tone.LevelDb() - 20.0 * std::log10(0.3 / std::sqrt(2.0))) < 0.01 && std::abs(tone.PeakDb() + 10.46) < 0.02,
          "level and peak in dB of full scale");
    Check(tone.wave[0] < -120 && tone.wave[1] > 120 && tone.wave[127] > 120, "the small wave reaches from its first to its last column");
    const auto& three = index->facts[RowOf(*index, "b/short.wav")].wave;
    Check(three[0] == three[1] && three[2] == -127 && three[6] == 0, "a recording of three samples has three columns");
    Check(index->File(RowOf(*index, "b/" + kUmlauts)) == kUmlauts && Found(*index, "b/" + kUmlauts).empty(),
          "a name with umlauts is read and kept as it is");

    Check(index->categories.size() == 1 && index->categories[0].name == "class" &&
              index->categories[0].values == std::vector<std::string>({"a", "b"}),
          "class folders: one column, the class");
    const auto table = cyxwiz::SoundIndexTable(*index);
    std::string columns;
    for (const auto& field : table->schema()->fields()) columns += (columns.empty() ? "" : " ") + field->name();
    Check(columns == "path file label label_name seconds sample_rate channels level_db peak_db silence clipped bytes readable "
                     "found copy_of",
          "the table's columns: " + columns);
    Check(table->ValidateFull().ok() && table->num_rows() == 11 && table->GetColumnByName("level_db")->null_count() == 3,
          "a level is null for the silent one and the two that cannot be read");
}

void TestKept(const fs::path& set) {
    std::printf("What was read is kept\n");
    Check(BuildSoundIndex(Load(set))->files_read == 0, "the same files again: none is read");
    WriteAudio(set / "a/quiet.wav", kWav, 8000, Tone(9000, 300.0, 8000, 0.3));
    fs::remove(set / "b/short.wav");
    auto index = BuildSoundIndex(Load(set));
    Check(index->files_read == 1 && index->Count() == 10, "a changed file is read alone: " + std::to_string(index->files_read));
    Check(Found(*index, "a/quiet.wav").empty(), "and is judged by what it holds now");
    Check(BuildSoundIndex(Load(set), {}, true)->files_read == 10, "asked to, all are read again");

    size_t calls = 0;
    WriteAudio(set / "a/new.wav", kWav, 8000, Tone(800, 300.0, 8000));
    const auto stopped = BuildSoundIndex(Load(set), [&](size_t, size_t) { return ++calls == 0; });
    Check(stopped == nullptr, "stopped: no index");
    Check(BuildSoundIndex(Load(set))->files_read == 1, "and nothing that was kept is lost");

    // Cut short, as by a crash.
    for (const auto& file : fs::directory_iterator(cyxwiz::ProjectCacheDir("audio")))
        if (Has(cyxwiz::PathText(file.path().filename()), "sounds_")) fs::resize_file(file.path(), 200);
    index = BuildSoundIndex(Load(set));
    Check(index->files_read == 11 && index->Count() == 11, "a damaged file of facts is made again");
}

void TestCategories(const fs::path& project) {
    std::printf("The columns that group the recordings\n");
    const fs::path set = project / "flat";
    std::string csv = "file,word,speaker,mic,note\n";
    for (int i = 0; i < 8; ++i) {
        const std::string name = "clip" + std::to_string(i) + ".wav";
        WriteAudio(set / name, kWav, 8000, Tone(1600, 200.0 + 20.0 * i, 8000));
        csv += name + "," + (i % 2 ? "yes" : "no") + "," + (i < 4 ? "J\xC3\xBCrgen" : "Ana") + "," + (i % 4 == 3 ? "" : "m1") +
               ",note " + std::to_string(i) + "\n";
    }
    csv += "gone.wav,no,Ana,m2,lost\n\nclip0.wav,no,J\xC3\xBCrgen,m1,again\n";
    Write(project / "flat.csv", csv);
    Entry entry;
    entry.folder_path = set;
    entry.labeled_subdirs = false;
    entry.csv_path = project / "flat.csv";
    entry.label_col = "word";
    entry.group_col = "speaker";
    entry.target_sr = 8000;
    cyxwiz::LoadAudioManifest(entry);
    const auto index = BuildSoundIndex(entry);
    std::string names;
    for (const auto& category : index->categories) names += category.name + "(" + std::to_string(category.values.size()) + ") ";
    Check(names == "class(2) speaker(2) mic(2) ", "class, group and the column with few values; notes group nothing: " + names);
    Check(index->categories[2].of_row[3] == -1 && index->categories[2].of_row[0] == 0, "an empty cell is in no group");
    Check(Found(*index, "gone.wav") == "Cannot be read", "a file that is not there");
    const size_t again = index->Count() - 1;
    Check(index->Count() == 10 && cyxwiz::SoundChecksText(index->checks[again]) == "Left out" && index->copy_of[again] == -1,
          "a file listed again is left out, and no copy of itself: " + index->Problem(again));
    Check(index->files_read == 9, "it is read once");
    const auto table = cyxwiz::SoundIndexTable(*index);
    Check(table->GetColumnByName("speaker") && table->GetColumnByName("mic") && table->GetColumnByName("mic")->null_count() == 2,
          "the columns are in the table, so a query can use them");

    // No labels, and recordings with their text.
    Entry bare;
    bare.folder_path = set;
    bare.labeled_subdirs = false;
    bare.target_sr = 8000;
    cyxwiz::LoadAudioManifest(bare);
    const sg::Recordings recordings(BuildSoundIndex(bare));
    cyxwiz::samples::Input in;
    in.source = &recordings;
    const auto view = cyxwiz::samples::Build(in);
    Check(recordings.Categories().empty() && view.choices.empty() && view.tags.front().empty() && view.shown.size() == 8,
          "a set without labels has no lists, and shows");

    // A table whose rows name the recordings.
    using data_columns_test::Refusal, data_columns_test::TableOf, data_columns_test::Texts, data_columns_test::Whole;
    cyxwiz::TableSounds sounds;
    sounds.folder = cyxwiz::PathText(set);
    sounds.column = "audio";
    sounds.table = TableOf({{"audio", Texts({"clip0.wav", "clip1", "clip2.wav", "clip3.wav", "clip1.wav", "lost.wav", std::nullopt, "lost.wav"})},
                            {"text", Texts({"Sentence number 0", "Sentence number 1", "Sentence number 2", "Sentence number 3", "Said again", "Gone", "No sound", "Gone"})},
                            {"speaker", Texts({"Ana", "Ana", "Ben", "Ben", "Ben", "Ben", "Ben", "Ben"})},
                            {"take", Whole({1, 2, 1, 2, 1, 2, 1, 2})}});
    const auto spoken_index = BuildSoundIndex(sounds);
    const sg::Recordings spoken(spoken_index);
    Check(spoken_index->Count() == 5 && Found(*spoken_index, "lost.wav") == "Cannot be read" &&
              Has(spoken_index->Problem(4), "'lost.wav', which is not there"),
          "each file a table's rows name is there once, and one that is missing says so: " + spoken_index->Problem(4));
    Check(cyxwiz::samples::Build({&spoken}).matching_text == "5 of 5 recordings of the column 'audio'" &&
              cyxwiz::samples::Build({&recordings}).matching_text == "8 of 8 recordings",
          "the page names the table's column: " + cyxwiz::samples::Build({&spoken}).matching_text);
    std::string groups;
    for (const auto& category : spoken.Categories()) groups += category.name + "(" + std::to_string(category.values.size()) + ") ";
    Check(groups == "speaker(2) take(2) ", "the columns of few values group them: " + groups);
    const size_t second = RowOf(*spoken_index, "clip1.wav");
    Check(spoken_index->Text(second) == "Sentence number 1" && spoken_index->categories[0].of_row[second] == 0,
          "of a file named twice the first row speaks");
    in.source = &spoken;
    in.search = "NUMBER 2";
    const size_t third = RowOf(*spoken_index, "clip2.wav");
    Check(cyxwiz::samples::Build(in).shown == std::vector<uint32_t>({static_cast<uint32_t>(third)}), "the column of texts can be searched");
    Check(Fact(spoken.Detail(third), "Text") == "Sentence number 2", "and is shown");
    Check(BuildSoundIndex(sounds)->files_read == 1, "the files are read once; the one that is not there is looked for again");
    Check(!BuildSoundIndex(sounds, [](size_t, size_t) { return false; }, true), "it can be stopped");
    sounds.column = "said";
    Check(Has(Refusal([&] { BuildSoundIndex(sounds); }), "no column 'said'"), "a column that is not there is named");
}

// A sample at full scale is another number in each format: 8 bits end at 127
// of 128, u-law and A-law below that.
void TestFullScale(const fs::path& project) {
    std::printf("Clipping in every format\n");
    const fs::path set = project / "full_scale";
    auto loud = Tone(8000, 200.0, 8000, 1.6);
    for (float& v : loud) v = std::clamp(v, -1.0f, 1.0f);
    std::vector<float> above = Tone(8000, 200.0, 8000, 0.9);  // cut off at the top alone
    for (float& v : above) v = std::clamp(v + 0.4f, -1.0f, 1.0f);
    const std::pair<const char*, int> formats[] = {
        {"8bit", SF_FORMAT_PCM_U8},   {"16bit", SF_FORMAT_PCM_16}, {"24bit", SF_FORMAT_PCM_24}, {"32bit", SF_FORMAT_PCM_32},
        {"float", SF_FORMAT_FLOAT},   {"ulaw", SF_FORMAT_ULAW},    {"alaw", SF_FORMAT_ALAW}};
    for (const auto& [name, format] : formats) {
        WriteAudio(set / "a" / (std::string(name) + ".wav"), SF_FORMAT_WAV | format, 8000, loud);
        WriteAudio(set / "a" / (std::string(name) + "_above.wav"), SF_FORMAT_WAV | format, 8000, above);
        WriteAudio(set / "b" / (std::string(name) + "_below.wav"), SF_FORMAT_WAV | format, 8000, Tone(8000, 200.0, 8000, 0.9));
    }
    const auto index = BuildSoundIndex(Load(set));
    for (const auto& [name, format] : formats) {
        const auto& both = index->facts[RowOf(*index, "a/" + std::string(name) + ".wav")];
        const auto& top = index->facts[RowOf(*index, "a/" + std::string(name) + "_above.wav")];
        // 40 samples a period; a sine of 1.6 is above 1 for 0.57 of them.
        Check(both.clipped >= 4000 && both.clipped <= 4800, std::string(name) + ": both sides are counted: " + std::to_string(both.clipped));
        Check(top.clipped >= 1800 && top.clipped <= 2600, std::string(name) + ": the top alone too: " + std::to_string(top.clipped));
        Check(index->facts[RowOf(*index, "b/" + std::string(name) + "_below.wav")].clipped == 0, std::string(name) + ": and none below it");
    }
    // The start of a FLAC file: samples it had, none that decode.
    WriteAudio(set / "b/cut.flac", kFlac, 8000, Tone(8000, 440.0, 8000));
    fs::resize_file(set / "b/cut.flac", 200);
    const auto cut = BuildSoundIndex(Load(set));
    Check(Found(*cut, "b/cut.flac") == "Cannot be read", "a file cut short is damaged, not empty: " + cut->Problem(RowOf(*cut, "b/cut.flac")));
}

// A file that could not be opened for a moment (another program had it) is
// read by the next index: the loaded set trains with it.
void TestOutOfReach(const fs::path& project) {
    std::printf("A file out of reach for a moment\n");
    const fs::path set = project / "reach";
    WriteAudio(set / "a/one.wav", kWav, 8000, Tone(800, 300.0, 8000));
    WriteAudio(set / "b/two.wav", kWav, 8000, Tone(800, 500.0, 8000));
    const Entry entry = Load(set);
    fs::rename(set / "a/one.wav", project / "elsewhere.wav");
    const auto without = BuildSoundIndex(entry);
    Check(Found(*without, "a/one.wav") == "Cannot be read" && Found(*without, "b/two.wav").empty(), "not there: it cannot be read");
    fs::rename(project / "elsewhere.wav", set / "a/one.wav");
    const auto index = BuildSoundIndex(entry);
    Check(index->files_read == 1 && Found(*index, "a/one.wav").empty(), "there again: it is read: " + index->Problem(RowOf(*index, "a/one.wav")));
}

// Rows the listing gave up on whose name is not the file's: "clip1" for
// clip1.wav.
void TestNamesWithoutExtension(const fs::path& project) {
    std::printf("Files named without their extension\n");
    const fs::path set = project / "stems";
    for (int i = 0; i < 4; ++i)
        WriteAudio(set / "in" / ("clip" + std::to_string(i) + ".wav"), kWav, 8000, Tone(1600, 200.0 + 20.0 * i, 8000));
    Write(set / "labels.csv", "id,label\nclip0,x\nclip1,y\nclip2,\nclip0,x\nclip9,y\n,y\n");
    Entry entry;
    entry.folder_path = set;
    entry.labeled_subdirs = false;
    entry.csv_path = set / "labels.csv";
    entry.target_sr = 8000;
    cyxwiz::LoadAudioManifest(entry);
    auto index = BuildSoundIndex(entry);
    const auto found = [&](size_t row) { return cyxwiz::SoundChecksText(index->checks[row]) + " (" + index->Problem(row) + ")"; };
    Check(index->checks[2] == cyxwiz::kSoundLeftOut, "a row without a label can be read, and is left out: " + found(2));
    Check(index->checks[3] == cyxwiz::kSoundLeftOut && index->copy_of[3] == -1, "a row listed again too, and is no copy: " + found(3));
    Check(index->checks[4] == cyxwiz::kSoundUnreadable && index->checks[5] == cyxwiz::kSoundUnreadable,
          "a row without a file cannot be read: " + found(4) + found(5));
    Check(fs::is_regular_file(index->Path(2)) && index->Path(3) == index->Path(0) && index->File(2) == "clip2.wav", "their files can be played");
    Check(index->files_read == 5, "each file is read once, the two rows without one are looked at: " + std::to_string(index->files_read));
    index = BuildSoundIndex(entry);
    Check(index->files_read == 2, "and only those two again: " + std::to_string(index->files_read));
}

// The labels file was changed after the set was loaded.
void TestLabelsFileChanged(const fs::path& project) {
    std::printf("A labels file changed after Apply\n");
    const fs::path set = project / "changed";
    std::string rows[4];
    for (int i = 0; i < 4; ++i) {
        const std::string name = "clip" + std::to_string(i);
        WriteAudio(set / (i == 3 ? "in" : "") / (name + ".wav"), kWav, 8000, Tone(1600, 200.0 + 20.0 * i, 8000));
        rows[i] = (i == 3 ? "in//" : "") + name + (i % 2 ? ".wav" : "") + (i < 2 ? ",x,near\n" : ",y,far\n");
    }
    const std::string header = "file,label,mic\n";
    Write(set / "labels.csv", header + rows[0] + rows[1] + rows[2] + rows[3]);
    Entry entry;
    entry.folder_path = set;
    entry.labeled_subdirs = false;
    entry.csv_path = set / "labels.csv";
    entry.target_sr = 8000;
    cyxwiz::LoadAudioManifest(entry);
    const auto names = [&] {
        const auto index = BuildSoundIndex(entry);
        std::string text;
        for (const auto& category : index->categories) text += category.name + " ";
        return text;
    };
    Check(names() == "class mic ", "its columns group the recordings: " + names());
    Write(set / "labels.csv", header + rows[2] + rows[3] + rows[0] + rows[1]);
    Check(names() == "class ", "in another order, its rows are other recordings: " + names());
    Write(set / "labels.csv", header + "clip0,x,near\nclip1.wav,y,near\nclip2,y,far\nin/clip3.wav,x,far\n");
    Check(names() == "class ", "with other labels, they are not those that were loaded: " + names());
}

// Saved by a program that writes Windows-1252.
void TestNotUtf8(const fs::path& project) {
    std::printf("A labels file that is not UTF-8\n");
    const fs::path set = project / "latin";
    std::string csv = "file,label,room,text\n";
    for (int i = 0; i < 4; ++i) {
        const std::string name = "clip" + std::to_string(i) + ".wav";
        WriteAudio(set / name, kWav, 8000, Tone(1600, 200.0 + 20.0 * i, 8000));
        csv += name + (i < 2 ? ",gr\xFCn,K\xFC" "che" : ",blau,Bad") + ",Satz \xE4 " + std::to_string(i) + "\n";
    }
    Write(set / "labels.csv", csv);
    Entry entry;
    entry.folder_path = set;
    entry.labeled_subdirs = false;
    entry.csv_path = set / "labels.csv";
    entry.target_sr = 8000;
    cyxwiz::LoadAudioManifest(entry);
    const auto index = BuildSoundIndex(entry);
    const auto valid = cyxwiz::SoundIndexTable(*index)->ValidateFull();
    Check(valid.ok(), "the index is a table a query can read: " + valid.ToString());
}

// One decode for the check of a set and for its index.
void TestHeardWhileChecked(const fs::path& project) {
    std::printf("Listened to while they are checked\n");
    const fs::path set = project / "heard";
    WriteSet(set);
    WriteAudio(set / "b/song.mp3", SF_FORMAT_MPEG | SF_FORMAT_MPEG_LAYER_III, 44100, Tone(30000, 440.0, 44100));
    const Entry known = Load(set);
    const auto alone = BuildSoundIndex(known, {}, true);
    // Checked again: what the project kept of it goes.
    for (const auto& file : fs::directory_iterator(cyxwiz::ProjectCacheDir("audio"))) fs::remove(file.path());
    Entry entry = known;
    const auto heard = std::make_shared<cyxwiz::HeardSounds>();
    cyxwiz::LoadAudioManifest(entry, {}, cyxwiz::HearWhileChecking(heard));
    const auto index = BuildSoundIndex(entry, {}, false, 0, heard.get());
    Check(alone->files_read == 12 && index->files_read == 0, "no file is read for the index: " + std::to_string(index->files_read));
    std::string other = entry.manifest->fingerprint == known.manifest->fingerprint ? "" : "fingerprint";
    for (size_t r = 0; r < index->Count(); ++r) {
        const auto& a = index->facts[r];
        const auto& b = alone->facts[r];
        const auto& row = entry.manifest->rows[r];
        const auto& was = known.manifest->rows[r];
        if (a.error != b.error || a.frames != b.frames || a.rms != b.rms || a.peak != b.peak || a.clipped != b.clipped ||
            a.silent_start != b.silent_start || a.silent_end != b.silent_end || a.digest != b.digest || a.wave != b.wave)
            other += " " + row.path;
        if (row.frames != was.frames || row.rms != was.rms || row.unusable != was.unusable || a.frames != row.frames)
            other += " row of " + row.path + " (" + was.unusable + "|" + row.unusable + ")";
    }
    Check(other.empty(), "the index and the check say what each says alone" + other);
    Check(BuildSoundIndex(Load(set))->files_read == 0, "and it is kept");
}

// The table queries read, and the work behind it, go with the recordings.
void TestService(const fs::path& project) {
    std::printf("The index of a loaded set\n");
    auto& registry = cyxwiz::DataRegistry::Instance();
    const std::string name = "clips", table = cyxwiz::DataRegistry::ImageIndexName(name);
    const auto wait = [](const auto& until) {
        for (int i = 0; i < 1000 && !until(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return until();
    };
    using State = cyxwiz::ImageIndexStatus::State;
    const auto ready = [&] { return cyxwiz::GetSoundIndexStatus(name).state == State::Ready; };
    const auto rows = [&] {
        const auto data = registry.GetArrowDataset(table);
        return data ? data->GetNumRows() : -1;
    };
    const fs::path few = project / "few", many = project / "many";
    for (int i = 0; i < 2; ++i) WriteAudio(few / "a" / (std::to_string(i) + ".wav"), kWav, 8000, Tone(800, 300.0 + i, 8000));
    for (int i = 0; i < 100; ++i) WriteAudio(many / "a" / (std::to_string(i) + ".wav"), kWav, 8000, Tone(800, 300.0 + i, 8000));
    const Entry first = Load(few), second = Load(many);
    registry.RegisterAudioDataset(name, first);
    cyxwiz::BuildSoundIndexInBackground(name, first);
    Check(wait(ready) && rows() == 2, "it is a table: " + std::to_string(rows()));

    cyxwiz::BuildSoundIndexInBackground(name, first);
    Check(rows() == 2, "made again of the same recordings, the table stays");
    Check(wait(ready), "and is made");
    registry.RegisterAudioDataset(name, second);
    cyxwiz::BuildSoundIndexInBackground(name, second);
    cyxwiz::StopSoundIndex(name);
    wait([&] { return cyxwiz::GetSoundIndexStatus(name).state != State::Building; });
    Check(rows() != 2, "other recordings under the name: the old table is not taken for theirs: " + std::to_string(rows()));

    registry.UnloadDataset(name);
    Check(rows() == -1, "unloaded, the table goes");
    registry.RegisterAudioDataset("other", first);
    cyxwiz::BuildSoundIndexInBackground("other", first);
    Check(!cyxwiz::GetSoundIndex(name) && cyxwiz::GetSoundIndexStatus(name).state == State::None, "and its index, with no window open");
    registry.UnloadDataset("other");

    // A table whose rows name recordings.
    const fs::path folder = few / "a";
    const auto said = data_columns_test::TableOf({{"file", data_columns_test::Texts({"0.wav", "1.wav"})}, {"said", data_columns_test::Texts({"none", "one"})}});
    registry.RegisterArrowTable(said, name);
    const cyxwiz::TableSounds sounds{registry.GetArrowDataset(name)->GetArrowTable(), "file", cyxwiz::PathText(folder)};
    cyxwiz::BuildSoundIndexInBackground(name, sounds);
    Check(wait(ready) && rows() == 2 && cyxwiz::GetSoundIndex(name)->Text(1) == "one", "a table's recordings have an index too");
    registry.RegisterArrowTable(data_columns_test::TableOf({{"file", data_columns_test::Texts({"1.wav"})}}), name);
    cyxwiz::ReleaseSoundIndexesOfUnloadedSets();
    Check(!cyxwiz::GetSoundIndex(name) && rows() == -1, "loaded again with other rows, its index and the index's table go");
    registry.UnloadDataset(name);
}

// The sounds of a table loaded by a Data Input: read once for the run, Compile
// and the index, by the first column of sounds in use.
void TestTableOfDataInput(const fs::path& project) {
    std::printf("The recordings of a loaded table\n");
    using data_columns_test::TableOf, data_columns_test::Texts;
    auto& registry = cyxwiz::DataRegistry::Instance();
    const std::string name = "talks", made = cyxwiz::DataRegistry::ImageIndexName(name);
    const fs::path folder = project / "talks";
    std::vector<std::optional<std::string>> voices, echoes, words;
    for (int i = 0; i < 6; ++i) {
        const std::string file = std::to_string(i) + ".wav";
        WriteAudio(folder / "voice" / file, kWav, 8000, Tone(800 + 80 * i, 300.0 + 40.0 * i, 8000));
        WriteAudio(folder / "echo" / file, kWav, 8000, Tone(1600 + 80 * i, 500.0 + 40.0 * i, 8000, 0.3));
        voices.push_back("voice/" + file);
        echoes.push_back("echo/" + file);
        words.push_back("word " + std::to_string(i));
    }
    const auto tasks_done = [] {
        for (int i = 0; i < 1000 && cyxwiz::AsyncTaskManager::Instance().HasActiveTasks(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    };
    registry.RegisterArrowTable(TableOf({{"word", Texts(words)}, {"voice", Texts(voices)}, {"echo", Texts(echoes)}}), name);
    gui::MLNode input;
    input.type = gui::NodeType::DataInput;
    input.parameters["file_path"] = cyxwiz::PathText(folder / "talks.csv");

    // Compile asks how long they are with the same column, folder and rate: they are kept for it.
    const auto voice = registry.GetArrowDataset(name)->GetArrowTable()->GetColumnByName("voice");
    const std::string beside = cyxwiz::PathText(fs::path(folder).make_preferred());
    const uint64_t before = cyxwiz::ColumnCheckSourcesGeneration();
    cyxwiz::IndexSoundsOfTable(name, input);
    tasks_done();
    const auto index = cyxwiz::GetSoundIndex(name);
    if (!index) return Check(false, "the table's recordings are indexed: " + cyxwiz::GetSoundIndexStatus(name).error);
    Check(index->column == "voice" && index->Count() == 6 && index->Text(2) == "word 2", "of the first column of sounds, found by its names: " + index->column);
    Check(index->files_read == 0, "each was decoded once, for the run and for the index: " + std::to_string(index->files_read));
    Check(cyxwiz::ColumnCheckSourcesGeneration() != before, "the graph on the canvas compiles again, now that they are known");
    const auto known = cyxwiz::KnownSoundsOfColumn(voice, beside, 0);
    Check(known && known->entry.manifest->fingerprint == index->recordings->manifest->fingerprint, "and a compile, which reads none, finds them");
    const auto alone = BuildSoundIndex({registry.GetArrowDataset(name)->GetArrowTable(), "voice", beside}, {}, true);
    std::string other;
    for (size_t r = 0; r < index->Count(); ++r)
        if (index->facts[r].digest != alone->facts[r].digest || index->facts[r].rms != alone->facts[r].rms) other += " " + index->Inside(r);
    Check(other.empty(), "they sound as an index of their own says" + other);
    Check(cyxwiz::HasRecordings(name) && cyxwiz::SoundColumnOf(name) == "voice" &&
              cyxwiz::RecordingsOf(name)->manifest == index->manifest && registry.GetArrowDataset(made),
          "Data Studio has them, and their table");

    cyxwiz::IndexSoundsOfTable(name, input);
    tasks_done();
    Check(cyxwiz::GetSoundIndex(name) == index, "asked again, nothing is read or made again");
    input.parameters[cyxwiz::kColumnReadingParameter] = cyxwiz::ColumnReadingText({{"voice", {{cyxwiz::kSampleRateReading, "4000"}}}});
    cyxwiz::IndexSoundsOfTable(name, input);
    tasks_done();
    Check(cyxwiz::GetSoundIndex(name) != index && cyxwiz::RecordingsOf(name)->target_sr == 4000, "read at another rate, they are other recordings");

    input.parameters["column_roles"] = R"({"voice": "ignore"})";
    cyxwiz::IndexSoundsOfTable(name, input);
    tasks_done();
    Check(cyxwiz::SoundColumnOf(name) == "echo", "turned off, the next column of sounds: " + cyxwiz::SoundColumnOf(name));
    input.parameters[cyxwiz::kColumnTypesParameter] = cyxwiz::ColumnTypesText({{"echo", "text"}});
    cyxwiz::IndexSoundsOfTable(name, input);
    tasks_done();
    Check(!cyxwiz::HasRecordings(name) && !cyxwiz::GetSoundIndex(name) && !registry.GetArrowDataset(made),
          "none in use: the index and its table go");

    // A graph of the open project names the file from the project's folder.
    const auto catalog = cyxwiz::GetGraphDatasetCatalog();
    auto of_project = catalog;
    of_project.saved_path = [&](const std::string& saved) { return cyxwiz::ResolveProjectDataPath(saved, cyxwiz::PathText(project)); };
    cyxwiz::SetGraphDatasetCatalog(of_project);
    gui::MLNode inside;
    inside.type = gui::NodeType::DataInput;
    inside.parameters["file_path"] = "talks/talks.csv";
    cyxwiz::IndexSoundsOfTable(name, inside);
    tasks_done();
    const auto found = cyxwiz::GetSoundIndex(name);
    Check(found && found->Count() == 6 && !(found->checks[0] & cyxwiz::kSoundUnreadable), "a project's graph names its table from the project: the recordings beside it are found");
    cyxwiz::SetGraphDatasetCatalog(catalog);

    input.parameters.erase("column_roles");
    cyxwiz::IndexSoundsOfTable(name, input);
    registry.UnloadDataset(name);
    tasks_done();
    Check(!cyxwiz::HasRecordings(name) && !registry.GetArrowDataset(made), "unloaded while they are read, nothing is left of them");
}

// libsndfile has one place for why a file did not open, which every open clears.
void TestReasons(const fs::path& set) {
    std::printf("Why a file cannot be read, while others are opened\n");
    const std::string alone = cyxwiz::AudioProcessing::CheckAudio(set / "b/broken.wav").error_message;
    std::atomic<int> other{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            for (int i = 0; i < 1500; ++i) {
                if ((i + t) % 2) cyxwiz::AudioProcessing::ReadAudioHeader(set / "b/short.wav");
                else other += cyxwiz::AudioProcessing::CheckAudio(set / "b/broken.wav").error_message != alone;
            }
        });
    for (auto& thread : threads) thread.join();
    Check(other == 0, "always what it says alone (" + alone + "): " + std::to_string(other) + " of 6000 said something else");
}

void TestTexts(const fs::path& set) {
    std::printf("What the page says\n");
    const sg::Recordings recordings(BuildSoundIndex(Load(set)));
    const SoundIndex& index = recordings.Index();
    const auto say = [&](const std::string& path) { return sg::Sentence(recordings, RowOf(index, path)); };
    Check(say("b/pauses.wav") == "Class b. 50 % of it is silence at the start and the end.", say("b/pauses.wav"));
    Check(say("a/silent.wav") == "Class a. It holds only silence.", say("a/silent.wav"));
    Check(Has(say("b/broken.wav"), "Class b. It cannot be used: the file cannot be opened"), say("b/broken.wav"));
    Check(say("b/stereo.wav") == "Class b. 0.10 s at -11.0 dB. Nothing found.", say("b/stereo.wav"));
    const auto facts = recordings.Detail(RowOf(index, "b/stereo.wav"));
    Check(Fact(facts, "Class") == "b" && Fact(facts, "Length") == "0.10 s" && Fact(facts, "Format") == "44.1 kHz, 2 channels",
          "its facts");
    Check(sg::FormatText(8000, 1, "16-bit") == "8 kHz, 16-bit, one channel" && sg::RateText(11025) == "11.025 kHz", "formats");
    cyxwiz::samples::Input in;
    in.source = &recordings;
    in.sort = "level";
    const auto view = cyxwiz::samples::Build(in);
    Check(view.files.front() == "silent.wav" && view.cells.front()[1] == "silent" && view.cells.back()[1].empty(),
          "quietest first, those that cannot be read last");
    std::string chips;
    for (const auto& chip : view.chips) chips += chip.label + " " + chip.count_text + ", ";
    Check(chips == "All 11, Quiet 2, Long silence 2, Cannot be read 1, Clipped 1, Exact copy 1, Empty 1, ", "the checks: " + chips);

    std::printf("The viewer's window\n");
    const sg::Window whole{0.0, 2.0};
    const sg::Window half = sg::Zoomed(whole, 0.5, 0.5, 2.0);
    Check(std::abs(half.from - 0.25) < 1e-9 && std::abs(half.to - 1.25) < 1e-9, "zooming keeps the place under the cursor");
    Check(sg::Zoomed(half, 100.0, 1.0, 2.0).Whole(2.0), "zooming out stops at the whole sound");
    Check(std::abs(sg::Zoomed(half, 1e-9, 1.0, 2.0).Length() - 0.01) < 1e-9, "zooming in stops at 10 ms");
    const sg::Window end = sg::Moved(half, 50.0, 2.0);
    Check(std::abs(end.to - 2.0) < 1e-9 && std::abs(end.Length() - 1.0) < 1e-9, "moving stops at the end");
    std::string marks;
    for (const auto& mark : sg::MarksIn({1.0, 1.4}, 5)) marks += mark.label + " ";
    Check(marks == "1.0 1.1 1.2 1.3 1.4 s ", "its times: " + marks);
}

void TestSpokenDigits() {
    std::printf("examples/datasets/spoken_digits\n");
    const fs::path folder = fs::path(__FILE__).parent_path().parent_path().parent_path() / "examples/datasets/spoken_digits";
    const Entry entry = Load(folder, folder / "utterances.csv", "speaker");
    const auto time = [&](const char* what) {
        const auto started = std::chrono::steady_clock::now();
        auto index = BuildSoundIndex(entry);
        std::printf("  %s: %.0f ms, %zu files read\n", what,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
                    index->files_read);
        return index;
    };
    const auto first = time("the first index");
    Check(first->files_read == 400, "the first index reads the 400 recordings");
    const auto index = time("opened again");
    Check(index->files_read == 0 && index->checks == first->checks, "opened again, none, and says the same");

    std::map<std::string, int> found, quiet_by, silence_by;
    double seconds = 0.0;
    int both = 0;
    const auto& speaker = index->categories.at(1);
    for (size_t r = 0; r < index->Count(); ++r) {
        seconds += index->facts[r].Seconds();
        const std::string who = speaker.values[static_cast<size_t>(speaker.of_row[r])];
        const uint32_t checks = index->checks[r];
        for (size_t c = 0; c < cyxwiz::SoundChecks().size(); ++c)
            if (checks >> c & 1u) ++found[cyxwiz::SoundChecks()[c].label];
        if (checks & cyxwiz::kSoundQuiet) ++quiet_by[who];
        if (checks & cyxwiz::kSoundLongSilence) ++silence_by[who];
        both += (checks & cyxwiz::kSoundQuiet) && (checks & cyxwiz::kSoundLongSilence);
    }
    std::string said;
    for (const auto& [what, n] : found) said += what + " " + std::to_string(n) + ", ";
    std::printf("  %.1f s of sound; %susual level %.1f dB\n", seconds, said.c_str(), index->usual_level_db);
    Check(speaker.name == "speaker" && speaker.values.size() == 4 && index->categories.size() == 3 &&
              index->categories[2].name == "text",
          "its class, speaker and word group it");
    Check(quiet_by == std::map<std::string, int>({{"theo", 100}}), "the quiet ones are all 100 of theo");
    Check(silence_by == std::map<std::string, int>({{"jackson", 10}, {"lucas", 48}}) && both == 0,
          "58 have long silence: 48 of lucas, 10 of jackson, none of the quiet ones");
    Check(found.size() == 2 && std::abs(seconds - 193.47) < 0.01, "nothing else is found in 193.5 s");
    const sg::Recordings recordings(index);
    const std::string sentence = sg::Sentence(recordings, RowOf(*index, "6/6_theo_3.wav"));
    Check(Has(sentence, "Class 6, speaker theo, text six. Very quiet: -49.6 dB, where most are near -2"), sentence);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_sound_index")) return 1;
    const fs::path project = fs::temp_directory_path() / "cyxwiz_sound_index_test";
    std::error_code ec;
    fs::remove_all(project, ec);
    cyxwiz::SetProjectCacheRoot(project);
    try {
        const fs::path set = project / cyxwiz::PathFromText("T\xC3\xB6ne");
        WriteSet(set);
        TestFacts(set);
        TestReasons(set);
        TestTexts(set);
        TestKept(set);
        TestCategories(project);
        TestFullScale(project);
        TestOutOfReach(project);
        TestNamesWithoutExtension(project);
        TestLabelsFileChanged(project);
        TestNotUtf8(project);
        TestHeardWhileChecked(project);
        TestService(project);
        TestTableOfDataInput(project);
        TestSpokenDigits();
    } catch (const std::exception& e) {
        Check(false, std::string("unexpected: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot("");
    fs::remove_all(project, ec);
    std::printf(failures == 0 ? "[PASS] sound index\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
