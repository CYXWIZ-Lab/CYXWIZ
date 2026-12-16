// A paired speech source (TOFIX251 251.11): recordings with their transcripts,
// one row of a CSV / TSV / pipe file each, read into the audio manifest
// (ListAudioClips, LoadAudioManifest). A text cell may hold the delimiter,
// quotes and letters outside ASCII; a BOM and CRLF line ends are read; paths
// are relative to the file's folder, with names outside ASCII; LJSpeech's
// metadata.csv (pipe, no header, quotes as text) loads as it is. A row that
// cannot be used says why with its line; a file given another text, speaker
// or durations is refused; every other set keeps its fingerprint.
//
// Until its batcher exists every place that takes an audio entry refuses a
// paired one by name: Compile, the training recipe and Run Test, the batcher,
// a wired Validation / Test set, Local Debug, remote job planning; the audit,
// the catalog and the run identity read it as what it is.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "audio_graph_test_util.h"
#include "oracle/oracle_test.h"

#include "../src/core/audio_clip_list.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_audit.h"
#include "../src/core/dataset_catalog.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/graph_training_job.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sha256_digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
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

// "Ångström_é", UTF-8 (escaped so the source's own encoding does not matter).
const std::string kNonAsciiStem = "\xC3\x85ngstr\xC3\xB6m_\xC3\xA9";

// The file's bytes as written: no newline translation.
void WriteBytes(const fs::path& path, const std::string& bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << bytes;
}

std::string Lines(const std::vector<std::string>& lines, const char* end) {
    std::string text;
    for (const auto& line : lines) text += line + end;
    return text;
}

void WriteClip(const fs::path& path, int n) { WriteAudio(path, kWav, 8000, Tone(800 + 40 * n, 300.0 + 50.0 * n, 8000)); }

Entry Paired(const fs::path& csv, const std::string& text_col = {}) {
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = csv;
    entry.folder_path = csv.parent_path();
    entry.text_col = text_col;
    entry.target_sr = 8000;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    return entry;
}

Entry Loaded(Entry entry) {
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

std::string Digest(const std::string& text) {
    cyxwiz::Sha256Hasher hasher;
    std::string digest, error;
    if (!hasher.Update(text, error) || !hasher.Finish(digest, error)) throw std::runtime_error(error);
    return digest;
}

// The text a set without paired cells or a group column always hashed.
std::string PlainFingerprint(const cyxwiz::AudioClipList& list) {
    std::string text = "audio_manifest_v1\n";
    for (const auto& name : list.class_names) text += "class|" + name + '\n';
    for (const auto& clip : list.clips)
        text += clip.name + '|' + std::to_string(clip.label) + '|' + std::to_string(clip.bytes) + '|' +
                std::to_string(clip.modified) + '|' + clip.unusable + '\n';
    return Digest(text);
}

// Class folders keep the fingerprint they always had (the labels CSV's is
// pinned in test_audio_manifest): their kept checks and prepared sets stay.
void TestOtherSetsKeepTheirFingerprint(const fs::path& root) {
    std::cout << "class folders keep their fingerprint\n";
    const fs::path folder = root / "classes";
    for (int i = 0; i < 4; ++i) WriteClip(folder / (i % 2 ? "dog" : "cat") / ("c" + std::to_string(i) + ".wav"), i);
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = 8000;
    entry.max_duration = 0.25f;
    cyxwiz::LoadAudioManifest(entry);
    Check(!entry.manifest->paired && entry.manifest->fingerprint == PlainFingerprint(cyxwiz::ListAudioClips(entry)),
          "class folders: the fingerprint is the one sets always had");
}

void TestRows(const fs::path& root) {
    std::cout << "rows of a paired speech file\n";
    const fs::path folder = root / "speech";
    const std::vector<std::string> stems = {"a", "b", "c", kNonAsciiStem, "d", "e", "f", "g"};
    for (size_t i = 0; i < stems.size(); ++i) WriteClip(folder / "wavs" / cyxwiz::PathFromText(stems[i] + ".wav"), static_cast<int>(i));
    const fs::path csv = folder / "metadata.csv";
    // A BOM, CRLF line ends; line numbers from the header's 1.
    const std::vector<std::string> lines = {
        "file,text,speaker",
        "wavs/a.wav,\"Hello, world\",anna",                         // 2: the delimiter inside quotes
        "wavs/b.wav,\"She said \"\"hi\"\"\",ben",                    // 3: quotes
        "wavs/c.wav,Gr\xC3\xBC\xC3\x9F" "e caf\xC3\xA9,anna",        // 4: letters outside ASCII
        "wavs/" + kNonAsciiStem + ".wav,  Upper Case Kept  ,ben",    // 5: a path outside ASCII, cell trimmed
        "wavs/missing.wav,gone,anna",                                // 6
        "wavs/d.wav,,anna",                                          // 7
        "wavs/e.wav,only two",                                       // 8
        "wavs/f.wav,no speaker,",                                    // 9
        "wavs/a.wav,\"Hello, world\",anna",                          // 10: listed again
        "wavs/g.wav,bad \xFF byte,anna",                             // 11
        "wavs/g.wav,\"a, \"\"quoted\"\" and | pipe\",ben",           // 12
    };
    WriteBytes(csv, "\xEF\xBB\xBF" + Lines(lines, "\r\n"));
    const Entry entry = Loaded(Paired(csv));
    const auto& rows = entry.manifest->rows;
    const auto text_of = [&](size_t i) { return rows.at(i).text; };
    Check(rows.size() == 11 && entry.num_samples == 5 && entry.manifest->paired && entry.num_classes == 0 &&
              entry.manifest->class_names.empty(),
          "11 rows, 5 usable, no classes: " + std::to_string(rows.size()) + " / " + std::to_string(entry.num_samples));
    Check(text_of(0) == "Hello, world", "a delimiter inside quotes is text: " + text_of(0));
    Check(text_of(1) == "She said \"hi\"", "doubled quotes are one quote: " + text_of(1));
    Check(text_of(2) == "Gr\xC3\xBC\xC3\x9F" "e caf\xC3\xA9", "letters outside ASCII kept as written: " + text_of(2));
    Check(rows[3].path == "wavs/" + kNonAsciiStem + ".wav" && rows[3].Usable() && text_of(3) == "Upper Case Kept",
          "a file named outside ASCII is found; the text is trimmed, its case kept until the fit: " + rows[3].path);
    Check(rows[0].speaker == "anna" && rows[1].speaker == "ben" && rows[0].label == -1, "speakers; no label");
    Check(text_of(10) == "a, \"quoted\" and | pipe" && rows[10].Usable(), "a later row of another file: " + text_of(10));
    const auto reason = [&](size_t i, const std::string& want) {
        Check(!rows.at(i).Usable() && rows[i].unusable == want, "unusable: " + rows.at(i).path + " (" + rows[i].unusable + ")");
    };
    reason(4, "line 6: the file is not in the paired speech file's folder");
    reason(5, "line 7: the row gives no text");
    reason(6, "line 8: it has 2 fields, the header 3 (a quoted field over several lines is not read)");
    reason(7, "line 9: the row gives no speaker (the speaker column)");
    reason(8, "listed again on line 10; its first row (line 2) is used");
    reason(9, "line 11: the row is not UTF-8 text");

    // The cells are in the fingerprint: another text is a change, named.
    auto edited = lines;
    edited[1] = "wavs/a.wav,\"Hello, there\",anna";
    WriteBytes(csv, "\xEF\xBB\xBF" + Lines(edited, "\r\n"));
    Check(cyxwiz::AudioManifestChange(entry) == "'wavs/a.wav' has another text",
          "a transcript edited since Apply: " + cyxwiz::AudioManifestChange(entry));
    Check(Loaded(Paired(csv)).manifest->fingerprint != entry.manifest->fingerprint, "another text, another fingerprint");
    WriteBytes(csv, "\xEF\xBB\xBF" + Lines(lines, "\r\n"));
    Check(cyxwiz::AudioManifestChange(entry).empty(), "the same file again: no change");

    // A group column keeps its rows together, as a labels CSV's does.
    Entry grouped = Paired(csv);
    grouped.group_col = "speaker";
    grouped = Loaded(grouped);
    Check(grouped.manifest->group_column == "speaker" &&
              grouped.manifest->group_names == std::vector<std::string>{"anna", "ben"} &&
              grouped.manifest->Groups().size() == rows.size(),
          "the speaker as the group column");

    // Read whole, by the loader's rule; the audit counts text, not classes.
    const auto audit = cyxwiz::DatasetAudit::AuditAudio("speech", entry);
    bool classes_asked = false, counted = false;
    for (const auto& issue : audit.issues) {
        classes_asked = classes_asked || issue.code == "missing_classes" || issue.code == "single_class";
        counted = counted || (issue.code == "paired_speech_rows" &&
                              Has(issue.message, "5 recordings with their text") && Has(issue.message, "2 speaker(s)"));
    }
    Check(!classes_asked && counted && !audit.HasErrors(), "the audit counts recordings with text and speakers");
}

void TestDurations(const fs::path& root) {
    std::cout << "durations from a column\n";
    const fs::path folder = root / "durations";
    const std::vector<std::string> stems = {"a", "b", "c", kNonAsciiStem, "d"};
    for (size_t i = 0; i < stems.size(); ++i) WriteClip(folder / "wavs" / cyxwiz::PathFromText(stems[i] + ".wav"), static_cast<int>(i));
    const fs::path csv = folder / "durations.csv";
    WriteBytes(csv, Lines({"file,text,durations",
                           "wavs/a.wav,abc,1 2 3",
                           "wavs/b.wav,abcd,1 2 3",
                           "wavs/c.wav,ab,1 -2",
                           "wavs/" + kNonAsciiStem + ".wav,\xC3\xA9!,4  5",
                           "wavs/d.wav,ab,1.5 2"},
                          "\n"));
    Entry entry = Paired(csv);
    entry.durations_mode = cyxwiz::AudioDurationsMode::Column;
    entry = Loaded(entry);
    const auto& rows = entry.manifest->rows;
    Check(entry.num_samples == 2 && rows[0].durations == std::vector<int32_t>{1, 2, 3} &&
              rows[3].durations == std::vector<int32_t>{4, 5},
          "one whole number per character; a letter outside ASCII is one character");
    Check(rows[1].unusable == "line 3: 3 durations for 4 characters", "count: " + rows[1].unusable);
    Check(rows[2].unusable == "line 4: the durations are not whole numbers of 0 or more", "sign: " + rows[2].unusable);
    Check(rows[4].unusable == "line 6: the durations are not whole numbers of 0 or more", "fraction: " + rows[4].unusable);
    Check(cyxwiz::SpeechDurationsText(rows[0].durations) == "1 2 3" && !cyxwiz::ParseSpeechDurations("1 x") &&
              cyxwiz::ParseSpeechDurations("")->empty() && !cyxwiz::ParseSpeechDurations("99999999999"),
          "the durations cell: written back as read; letters and numbers past int32 refused");

    // Column mode with no durations column is refused at Apply.
    Entry none = Paired(folder / "plain.csv");
    WriteBytes(folder / "plain.csv", Lines({"file,text", "wavs/a.wav,abc"}, "\n"));
    none.durations_mode = cyxwiz::AudioDurationsMode::Column;
    const std::string refused = ThrownBy([&] { Loaded(none); });
    Check(Has(refused, "durations are read from a column, and none is named durations"), "no column: " + refused);
}

void TestFileShapes(const fs::path& root) {
    std::cout << "LJSpeech and other file shapes\n";
    const fs::path lj = root / "LJSpeech";
    WriteClip(lj / "wavs" / "LJ001-0001.wav", 1);
    WriteClip(lj / "wavs" / "LJ001-0002.wav", 2);
    WriteBytes(lj / "metadata.csv",
               Lines({"LJ001-0001|Printing, in the \"only\" sense|printing, in the only sense",
                      "LJ001-0002|In being comparatively modern.|in being comparatively modern."},
                     "\n"));
    Entry entry = Paired(lj / "metadata.csv", "column 3");
    entry.filename_col = "column 1";
    entry.has_header = false;
    entry.quote = '\0';
    entry.delimiter = '|';
    const Entry normalised = Loaded(entry);
    Check(normalised.num_samples == 2 && normalised.manifest->rows[0].path == "wavs/LJ001-0001.wav" &&
              normalised.manifest->rows[0].text == "printing, in the only sense",
          "LJSpeech: the id finds wavs/<id>.wav, column 3 the normalised text");
    entry.text_col = "column 2";
    const Entry raw = Loaded(entry);
    Check(raw.manifest->rows[0].text == "Printing, in the \"only\" sense", "quotes off: quotes are text: " +
                                                                                raw.manifest->rows[0].text);
    entry.text_col.clear();
    const std::string unnamed = ThrownBy([&] { Loaded(entry); });
    Check(Has(unnamed, "no text column"), "no header and no text column named: " + unnamed);

    const fs::path shapes = root / "shapes";
    WriteClip(shapes / "wavs" / "a.wav", 3);
    WriteBytes(shapes / "pipe.txt", Lines({"file|text", "wavs/a.wav|Hello, world"}, "\n"));
    const Entry piped = Loaded(Paired(shapes / "pipe.txt"));
    Check(piped.manifest->rows[0].text == "Hello, world", "a pipe header is found: " + piped.manifest->rows[0].text);
    WriteBytes(shapes / "utf16.csv", std::string("\xFF\xFE" "f\0i\0l\0e\0", 10));
    Check(Has(ThrownBy([&] { Loaded(Paired(shapes / "utf16.csv")); }), "is UTF-16 text: save the file as UTF-8"),
          "a UTF-16 file is refused");
    WriteBytes(shapes / "empty.csv", "\r\n\r\n");
    Check(Has(ThrownBy([&] { Loaded(Paired(shapes / "empty.csv")); }), "is empty"), "an empty file is refused");
    WriteBytes(shapes / "words.csv", Lines({"file,words", "wavs/a.wav,abc"}, "\n"));
    Check(Has(ThrownBy([&] { Loaded(Paired(shapes / "words.csv")); }), "no text column"),
          "no column named as text is refused");
    Check(Has(ThrownBy([&] { Loaded(Paired(shapes / "words.csv", "transcript_x")); }),
              "the text column 'transcript_x' is not in the header (file, words)"),
          "a text column not in the header is refused");

    // One file, two texts or two speakers: refused, naming the cell and both lines.
    WriteBytes(shapes / "twice.csv", Lines({"file,text,speaker", "wavs/a.wav,one,anna", "wavs/a.wav,two,anna"}, "\n"));
    const std::string two_texts = ThrownBy([&] { Loaded(Paired(shapes / "twice.csv")); });
    Check(Has(two_texts, "1 row(s) give a file another value than its first row") &&
              Has(two_texts, "'wavs/a.wav' (text on line 2: one, on line 3: two)"),
          "a file given two texts: " + two_texts);
    WriteBytes(shapes / "twice.csv", Lines({"file,text,speaker", "wavs/a.wav,one,anna", "wavs/a.wav,one,ben"}, "\n"));
    const std::string two_speakers = ThrownBy([&] { Loaded(Paired(shapes / "twice.csv")); });
    Check(Has(two_speakers, "'wavs/a.wav' (speaker on line 2: anna, on line 3: ben)"),
          "a file given two speakers: " + two_speakers);
}

// Every place that takes an audio entry refuses a paired one by name until
// its batcher exists.
void TestRefusals(const fs::path& root) {
    std::cout << "a paired set is refused where clips are read\n";
    namespace ag = cyxwiz::test::audio_graph;
    const fs::path folder = root / "refusals";
    WriteClip(folder / "wavs" / "a.wav", 1);
    WriteClip(folder / "wavs" / "b.wav", 2);
    WriteBytes(folder / "metadata.csv", Lines({"file,text", "wavs/a.wav,one", "wavs/b.wav,two"}, "\n"));
    const Entry entry = Loaded(Paired(folder / "metadata.csv"));
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterAudioDataset("paired_refusals", entry);

    auto graph = ag::AudioGraph("paired_refusals", {{ag::T::Dense, ag::kScores}});
    for (auto& node : graph.nodes)
        if (node.type == ag::T::DataInput) {
            node.parameters["file_category"] = "paired_speech";
            node.parameters["file_path"] = cyxwiz::PathText(folder / "metadata.csv");
        }
    const auto config = ag::Compile(graph);
    Check(Has(ag::ErrorsOf(config), "A paired speech Data Input gives text, speaker and audio together; this build "
                                    "cannot train a graph on it yet"),
          "Compile refuses it: " + ag::ErrorsOf(config));

    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(entry);
    Check(!recipe && Has(recipe.error, "'metadata.csv' is paired speech (recordings with their text)"),
          "the training recipe (training and Run Test) refuses it: " + recipe.error);
    const std::string batcher = ThrownBy([&] {
        (void)cyxwiz::MakeAudioTrainingBatcher(entry, config, 2, cyxwiz::SampleSplitSettings{}, nullptr);
    });
    Check(Has(batcher, "is paired speech"), "the audio batcher refuses it: " + batcher);

    cyxwiz::TrainingConfiguration sampled;
    sampled.dataset_name = "paired_refusals";
    const auto sample = cyxwiz::MakeDebugSample(sampled, {});
    Check(Has(sample.unavailable, "'paired_refusals' is paired speech"), "Local Debug: " + sample.unavailable);

    // Wired as the Test set of a set of classes.
    const fs::path classes = root / "refusal_classes";
    for (int i = 0; i < 4; ++i) WriteClip(classes / (i % 2 ? "dog" : "cat") / ("c" + std::to_string(i) + ".wav"), i);
    Entry training;
    training.folder_path = classes;
    training.target_sr = 8000;
    training.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(training);
    cyxwiz::TrainingConfiguration wired;
    wired.dataset_roles.test.dataset_name = "paired_refusals";
    const std::string test_role = ThrownBy([&] {
        (void)cyxwiz::AudioTrainingRecipe(training).make_test(wired, 2, nullptr, [] { return false; });
    });
    Check(Has(test_role, "'paired_refusals' is paired speech") && Has(test_role, "(wired as test)"),
          "a wired Test set: " + test_role);

    // Remote planning refuses it; the catalog and the run identity read it as what it is.
    nlohmann::json document = {{"nodes", nlohmann::json::array()}, {"links", nlohmann::json::array()}};
    document["nodes"].push_back({{"id", 1}, {"type", static_cast<int>(ag::T::DataInput)}, {"name", "Speech"},
                                 {"parameters", {{"dataset_name", "paired_refusals"},
                                                 {"file_category", "paired_speech"},
                                                 {"file_path", "metadata.csv"}}}});
    cyxwiz::GraphJobDatasetPlan plan;
    std::string plan_error;
    Check(!cyxwiz::PlanGraphJobDatasets(document.dump(), plan, plan_error) &&
              Has(plan_error, "Data Input 'Speech' reads paired speech"),
          "remote training: " + plan_error);
    const auto listed = cyxwiz::DatasetCatalog::Instance().Resolve("paired_refusals");
    Check(listed && listed->modality == cyxwiz::DatasetModality::PairedSpeech &&
              listed->storage == cyxwiz::DatasetStorageKind::AudioCached,
          "the catalog says paired speech, kept as audio (Storage, prune)");
    const auto identity = cyxwiz::GraphRunIdentity("{}", graph.nodes, graph.links, "");
    Check(Has(identity.dataset_manifest_json, "metadata.csv"),
          "the run identity reads the paired file (its texts), the recordings through the run's fingerprints");
    registry.UnregisterAudioDataset("paired_refusals");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_paired_speech_source")) return 1;
    const fs::path root = fs::temp_directory_path() / ("cyxwiz_paired_speech_" +
                                                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    try {
        TestOtherSetsKeepTheirFingerprint(root);
        TestRows(root);
        TestDurations(root);
        TestFileShapes(root);
        TestRefusals(root);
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
