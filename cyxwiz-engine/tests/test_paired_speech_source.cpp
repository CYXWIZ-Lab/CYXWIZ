// A paired speech source (TOFIX251 251.11): recordings with their transcripts,
// one row of a CSV / TSV / pipe file each, read into the audio manifest
// (ListAudioClips, LoadAudioManifest). A text cell may hold the delimiter,
// quotes and letters outside ASCII; a BOM and CRLF line ends are read; paths
// are relative to the file's folder, with names outside ASCII; LJSpeech's
// metadata.csv (pipe, no header, quotes as text) loads as it is. A row that
// cannot be used says why with its line; a file given another text, speaker
// or durations is refused; every other set keeps its fingerprint. In a
// tab-separated file an empty first or last cell is a cell (only the line
// end comes off a line); blank lines and lines of tabs alone are skipped.
//
// Read as labelled clips, every place that takes an audio entry refuses a
// paired one by name: Compile (its Data Loader gives Data and Labels; its
// parts leave by the Data Loader's pins, TOFIX251 251.13, 251.13b), the
// training recipe and Run Test, the batcher, a wired Validation / Test set, Local Debug,
// remote job planning; the audit, the catalog and the run identity read it as
// what it is.
//
// Fitted on the Train rows only (paired_speech_text.h): the character
// vocabulary (count, then character; the four special tokens first), ids that
// read back as the normalised text, characters it lacks read as [UNK] and
// counted; the speaker map by name, the same whatever the rows' order; a
// lower case that maps each character to one; durations within 2 frames
// fitted on the last token and the ones before it, never below 0; further
// off refused naming the line, both numbers and the hop.
//
// Against Python (fixtures/data_parity_speech.json,
// computation_truth/reference/generate_speech_parity_fixtures.py): a pipe file
// of 12 recordings of 4 speakers read as the csv module reads it, the split
// with each speaker's rows in one part, the vocabulary, every row's ids and
// the characters each part lacks, the speaker map, and the Mel set (Features,
// Whole) prepared through PrepareAudioSet against torchaudio's
// MelSpectrogram and AmplitudeToDB. Then the batches of RecordingsBatcher
// (TOFIX251 251.12) on the same file, durations from its column and
// Normalize per bin: the per-bin statistics, and every batch of Train epochs
// 1-2 (the order from the epoch's seed), Validation and Test field by field
// against Python's: rows, `last`, text ids padded with 0 and their lengths,
// speaker ids (-1 for a speaker without Train rows), the durations fitted to
// each row's frames padded with 0, each row's own frames and the scaled Mel
// padded with 0. Twice: batches of 4 (Train ends in a batch of 2), and with
// drop-last (the batch of 2 left out, the batch count one less, the batch
// before it the last).
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "audio_graph_test_util.h"
#include "oracle/oracle_test.h"
#include "recordings_run_test_util.h"

#include "../src/core/audio_clip_list.h"
#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_audit.h"
#include "../src/core/dataset_catalog.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/fitted_step.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/graph_training_job.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/path_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sample_split.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/training_checkpoint.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/tokenizer.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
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
    // What the dialog shows: each reason with its line, once.
    cyxwiz::AudioManifestRow undecoded;
    undecoded.line = 5;
    undecoded.unusable = "the file cannot be opened as audio";
    Check(undecoded.WhyLeftOut() == "line 5: the file cannot be opened as audio" && rows[4].WhyLeftOut() == rows[4].unusable &&
              rows[8].WhyLeftOut() == rows[8].unusable && rows[0].WhyLeftOut().empty(),
          "a file that does not decode is named with its line too: " + undecoded.WhyLeftOut());
    // The Data Input's checks count each reason by its kind.
    using P = cyxwiz::PairedSpeechProblem;
    const std::vector<P> kinds = {P::None, P::None, P::None, P::None, P::Audio, P::EmptyText, P::Unreadable,
                                  P::NoSpeaker, P::ListedAgain, P::Unreadable, P::None};
    bool kinds_match = true;
    for (size_t i = 0; i < kinds.size() && i < rows.size(); ++i)
        kinds_match = kinds_match && cyxwiz::PairedSpeechProblemOf(rows[i].unusable) == kinds[i];
    Check(kinds_match, "each reason read back as its kind (missing file, empty text, fields, speaker, listed again, UTF-8)");
    Check(cyxwiz::PairedSpeechProblemOf("the file has no audio stream") == P::Audio,
          "a reason without a line (the decoder's) is the audio's");

    // The cells are in the fingerprint: another text is a change, named.
    // (Both rows of the file that is listed twice: with one edited they differ
    // and the set is refused.)
    auto edited = lines;
    edited[1] = edited[9] = "wavs/a.wav,\"Hello, there\",anna";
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
    Check(entry.num_samples == 2 && rows[0].durations == std::vector<double>{1, 2, 3} &&
              rows[3].durations == std::vector<double>{4, 5},
          "one whole number per character; a letter outside ASCII is one character");
    const auto not_whole = [](int line) {
        return "line " + std::to_string(line) + ": the durations are not whole numbers of 0 or more; seconds or "
               "milliseconds are chosen under Counted in";
    };
    Check(rows[1].unusable == "line 3: 3 durations for 4 characters", "count: " + rows[1].unusable);
    Check(rows[2].unusable == not_whole(4), "sign: " + rows[2].unusable);
    Check(cyxwiz::PairedSpeechProblemOf(rows[1].unusable) == cyxwiz::PairedSpeechProblem::Durations &&
              cyxwiz::PairedSpeechProblemOf(rows[2].unusable) == cyxwiz::PairedSpeechProblem::Durations,
          "both durations reasons are read back as durations");
    Check(rows[4].unusable == not_whole(6), "fraction: " + rows[4].unusable);
    Check(cyxwiz::SpeechDurationsText(rows[0].durations) == "1 2 3" && !cyxwiz::ParseSpeechDurations("1 x") &&
              cyxwiz::ParseSpeechDurations("")->empty() && !cyxwiz::ParseSpeechDurations("99999999999"),
          "the durations cell: written back as read; letters and numbers past int32 refused");

    // The same file counted in seconds: 1.5 is a number, -2 is not; whole
    // numbers keep the manifest's fingerprint, whatever they count.
    Entry timed = Paired(csv);
    timed.durations_mode = cyxwiz::AudioDurationsMode::Column;
    timed.durations_count.unit = cyxwiz::AudioDurationsUnit::Seconds;
    timed = Loaded(timed);
    Check(timed.num_samples == 3 && timed.manifest->rows[4].durations == std::vector<double>{1.5, 2} &&
              timed.manifest->rows[2].unusable == "line 4: the durations are not numbers of 0 or more, such as 0.081" &&
              cyxwiz::PairedSpeechProblemOf(timed.manifest->rows[2].unusable) == cyxwiz::PairedSpeechProblem::Durations,
          "in seconds: decimals are read, a sign is not: " + timed.manifest->rows[2].unusable);
    Entry frames = Paired(csv);
    frames.durations_mode = cyxwiz::AudioDurationsMode::Column;
    frames.durations_count = {cyxwiz::AudioDurationsUnit::Frames, 128, 16000};
    frames = Loaded(frames);
    Check(frames.manifest->fingerprint == entry.manifest->fingerprint,
          "frames of another hop: the file's numbers are kept, and the files are the same files");
    using D = std::vector<double>;
    const auto seconds = [](const char* cell) { return cyxwiz::ParseSpeechDurations(cell, cyxwiz::AudioDurationsUnit::Seconds); };
    Check(seconds("0.081 .5\t2. 0") == D{0.081, 0.5, 2, 0} && !seconds("1.2.3") && !seconds(".") && !seconds("+1") &&
              !seconds("1e2") && !seconds("0,5") && !seconds("nan") && !seconds("inf") && !seconds("0x1"),
          "a decimal cell: digits and one point only");
    Check(!cyxwiz::ParseSpeechDurations("1.0", cyxwiz::AudioDurationsUnit::Frames), "a fraction of a frame is refused");
    Check(cyxwiz::SpeechDurationsText(D{0.081, 100000, 2147483647, 0}) == "0.081 100000 2147483647 0",
          "written back with the fewest digits, never with an exponent");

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

// Every place that reads an audio entry as labelled clips refuses a paired
// one by name; it trains through its Data Loader's named pins.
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
    // Read as clips through the Data Loader's Data: Compile says how the set
    // leaves.
    const auto config = ag::Compile(graph);
    Check(Has(ag::ErrorsOf(config), "'Loader' gives Data and Labels, and 'Data Input' holds recordings with their "
                                    "texts, which leave the Data Loader by a pin each: choose Match to the data again "
                                    "in its Properties, then wire the pins"),
          "Compile refuses it: " + ag::ErrorsOf(config));

    // The recipe is the speech one (it trains through the named pins); a run
    // that reads the set as clips (no named pins) is refused by name, in
    // training and in Run Test.
    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(entry);
    cyxwiz::TrainingConfiguration as_clips;
    as_clips.dataset_name = "paired_refusals";
    std::string made_error;
    const bool made = recipe && recipe.make(as_clips, 2, made_error) != nullptr;
    Check(recipe && !made && Has(made_error, "'metadata.csv' is paired speech (recordings with their text)"),
          "training refuses it read as clips: " + made_error);
    const std::string tested =
        recipe.make_test ? ThrownBy([&] { (void)recipe.make_test(as_clips, 2, nullptr, [] { return false; }); })
                         : std::string();
    Check(Has(tested, "'metadata.csv' is paired speech"), "Run Test refuses it read as clips: " + tested);
    const std::string batcher = ThrownBy([&] {
        (void)cyxwiz::MakeAudioTrainingBatcher(entry, config, 2, cyxwiz::SampleSplitSettings{}, nullptr);
    });
    Check(Has(batcher, "is paired speech"), "the audio batcher refuses it: " + batcher);

    cyxwiz::TrainingConfiguration sampled;
    sampled.dataset_name = "paired_refusals";
    const auto sample = cyxwiz::MakeDebugSample(sampled, {});
    Check(Has(sample.unavailable, "'paired_refusals' is paired speech"), "Local Debug: " + sample.unavailable);
    // An incomplete binding without a target cannot provide a debug step.
    cyxwiz::CompiledFieldPin text_pin;
    text_pin.name = "text";
    text_pin.pin_id = 12;
    text_pin.role = cyxwiz::FieldRole::Input;
    sampled.fields = {text_pin};
    const auto fielded = cyxwiz::MakeDebugSample(sampled, {});
    Check(fielded.unavailable == cyxwiz::kMissingDebugFields, "Local Debug on named pins: " + fielded.unavailable);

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

cyxwiz::AudioManifest Texts(const std::vector<std::pair<std::string, std::string>>& rows) {
    cyxwiz::AudioManifest manifest;
    manifest.paired = true;
    for (const auto& [text, speaker] : rows) {
        cyxwiz::AudioManifestRow row;
        row.path = "wavs/" + std::to_string(manifest.rows.size()) + ".wav";
        row.text = text;
        row.speaker = speaker;
        row.line = manifest.rows.size() + 2;
        manifest.rows.push_back(std::move(row));
    }
    return manifest;
}

cyxwiz::SpeechTokenIds Encoded(const cyxwiz::AudioManifest& manifest, const std::vector<size_t>& rows,
                              const cyxwiz::CharacterVocabulary& vocabulary, cyxwiz::SpeechUnknownCharacters* unknown) {
    std::vector<std::string> texts;
    for (const size_t row : rows) texts.push_back(manifest.rows[row].text);
    return cyxwiz::EncodeSpeechText(texts, vocabulary, unknown);
}

std::string Decoded(const cyxwiz::SpeechTokenIds& ids, size_t row, const std::vector<std::string>& tokens) {
    std::string text;
    for (int32_t i = ids.offsets.at(row); i < ids.offsets.at(row + 1); ++i) text += tokens.at(static_cast<size_t>(ids.ids[i]));
    return text;
}

void TestVocabulary() {
    std::cout << "the character vocabulary, fitted on the Train rows\n";
    // Rows 0-2 are Train; row 3 (Test) has characters Train does not.
    const auto manifest = Texts({{"Abba", "theo"}, {"bad", "george"}, {"  Cab ", "lucas"}, {"D\xC3\xA9\xE2\x82\xAC", "jackson"}});
    const std::vector<size_t> train = {0, 1, 2}, test = {3};
    const cyxwiz::FittedStep step = cyxwiz::FitCharacterVocabulary(manifest, train, true, "Speech");
    const std::vector<std::string> want = {"[PAD]", "[UNK]", "[BOS]", "[EOS]", "a", "b", "c", "d"};
    Check(step.kind == cyxwiz::kTextCharacters && step.node == "Speech" && step.fitted_on == 3 &&
              step.text.at("tokens") == want && step.state.at("version") == std::vector<double>{1.0} &&
              step.state.at("lowercase") == std::vector<double>{1.0},
          "the Train rows' characters by count, then by character, after the four special tokens");
    const cyxwiz::CharacterVocabulary vocabulary = cyxwiz::CharacterVocabularyOf(step);
    const auto train_ids = Encoded(manifest, train, vocabulary, nullptr);
    Check(train_ids.offsets == std::vector<int32_t>{0, 4, 7, 10} &&
              std::vector<int32_t>(train_ids.ids.begin(), train_ids.ids.begin() + 4) == std::vector<int32_t>{4, 5, 5, 4} &&
              Decoded(train_ids, 0, vocabulary.tokens) == "abba" && Decoded(train_ids, 1, vocabulary.tokens) == "bad" &&
              Decoded(train_ids, 2, vocabulary.tokens) == "cab",
          "ids in one buffer with offsets; they read back as the normalised Train texts");
    cyxwiz::SpeechUnknownCharacters unknown;
    const auto test_ids = Encoded(manifest, test, vocabulary, &unknown);
    Check(test_ids.ids == std::vector<int32_t>{7, 1, 1} &&
              unknown == cyxwiz::SpeechUnknownCharacters{{"\xC3\xA9", 1}, {"\xE2\x82\xAC", 1}},
          "a character the Train rows do not have is [UNK] (1), counted");
    const std::string said = cyxwiz::SpeechUnknownCharactersText("Test", unknown);
    Check(said == "Test: 2 characters the Train rows do not have ('\xC3\xA9' x1, '\xE2\x82\xAC' x1), read as unknown" &&
              cyxwiz::SpeechUnknownCharactersText("Validation", {}).empty(),
          "and said by part: " + said);

    // Case kept: another vocabulary; a changed setting is refused by name.
    const auto kept = cyxwiz::CharacterVocabularyOf(cyxwiz::FitCharacterVocabulary(manifest, train, false, "Speech"));
    Check(!kept.lowercase && std::find(kept.tokens.begin(), kept.tokens.end(), "A") != kept.tokens.end() &&
              Has(cyxwiz::SpeechLowercaseChange(vocabulary, false), "turn Lower case back on") &&
              Has(cyxwiz::SpeechLowercaseChange(kept, true), "turn Lower case off") &&
              cyxwiz::SpeechLowercaseChange(vocabulary, true).empty(),
          "the case kept is another vocabulary; reading with the other setting is refused");

    // One character to one: the counts the durations follow do not change.
    const std::string dotted = cyxwiz::NormalizeSpeechText("\xC4\xB0", true), sharp = cyxwiz::NormalizeSpeechText("\xC3\x9F", true);
    Check(dotted == "\xC4\xB1" && sharp == "\xC3\x9F" && cyxwiz::SpeechCharacterCount(dotted) == 1 &&
              cyxwiz::NormalizeSpeechText(" \xC3\x80\xC3\x89x\t", true) == "\xC3\xA0\xC3\xA9x",
          "lower case: dotted capital I to dotless i, sharp s kept, one character each");

    // Another version, or a vocabulary without its setting, is refused by name.
    auto later = step;
    later.state["version"] = {2.0};
    Check(Has(ThrownBy([&] { (void)cyxwiz::CharacterVocabularyOf(later); }), "another version of the Engine"),
          "a later Engine's vocabulary is refused");
    auto unsaid = step;
    unsaid.state.erase("lowercase");
    Check(Has(ThrownBy([&] { (void)cyxwiz::CharacterVocabularyOf(unsaid); }), "whether the case was lowered"),
          "a vocabulary that does not say its case is refused");
}

// The vocabulary and the ids are the backend's Character tokenizer's, for
// texts of every length of character, and for bytes that are not UTF-8.
void TestAsTheTokenizer() {
    const std::vector<std::string> pieces = {"a", "B", "z", " ", "\t", "7", ".", std::string(1, '\0'), "\xC3\xA9", "\xC3\x89", "\xC4\xB0", "\xCE\xA9", "\xE2\x82\xAC",
                                             "\xE2\x84\xAA", "\xE4\xBD\xA0", "\xF0\x9F\x98\x80", "\xC3", "\xA9", "\xE2\x82", "\xF0\x9F", "\xFF", "\xC0\x80", "\xF8\x80", "\xED\xA0\x80"};
    uint32_t state = 7;
    const auto below = [&state](size_t n) { return static_cast<size_t>((state = state * 1664525u + 1013904223u) >> 8) % n; };
    size_t right = 0;
    constexpr size_t kSets = 200;
    for (size_t set = 0; set < kSets; ++set) {
        const bool lowercase = set % 2 == 0;
        std::vector<std::string> texts(40), trimmed;
        for (size_t t = 0; t < texts.size(); ++t) {
            const size_t known = t < 20 ? 3 + below(pieces.size() - 3) : pieces.size();  // the later texts have characters the first do not
            for (size_t n = below(12); n > 0; --n) texts[t] += pieces[below(known)];
            trimmed.push_back(cyxwiz::NormalizeSpeechText(texts[t], false));
        }
        cyxwiz::Tokenizer tokenizer(cyxwiz::TokenizerType::Character);
        tokenizer.SetLowercase(lowercase);
        tokenizer.SetPadding(false);
        tokenizer.SetTruncation(false);
        tokenizer.Train({trimmed.begin(), trimmed.begin() + 20}, 1, -1);

        cyxwiz::CharacterCounts counts;
        for (size_t t = 0; t < 20; ++t) counts.Add(texts[t]);
        const auto step = counts.Fit(lowercase, "t");
        const auto vocabulary = cyxwiz::CharacterVocabularyOf(step);
        cyxwiz::SpeechUnknownCharacters unknown, expected_unknown;
        const auto ids = cyxwiz::EncodeSpeechText(texts, vocabulary, &unknown);
        bool same = vocabulary.tokens == tokenizer.GetVocabulary().GetWords() && step.fitted_on == 20;
        for (size_t t = 0; t < texts.size(); ++t) {
            const auto tokens = tokenizer.Tokenize(trimmed[t]);
            same = same && std::equal(ids.ids.begin() + ids.offsets[t], ids.ids.begin() + ids.offsets[t + 1], tokens.token_ids.begin(), tokens.token_ids.end());
            for (size_t i = 0; i < tokens.token_ids.size(); ++i)
                if (tokens.token_ids[i] == tokenizer.GetUnkId()) ++expected_unknown[tokens.tokens[i]];
        }
        right += same && unknown == expected_unknown;
    }
    Check(right == kSets, "random texts have the vocabulary, the ids and the unknown characters of the tokenizer: " + std::to_string(right) + " of " + std::to_string(kSets));
}

void TestSpeakers() {
    std::cout << "the speakers of the Train rows\n";
    const auto manifest = Texts({{"a", "theo"}, {"b", "george"}, {"c", "lucas"}, {"d", "theo"}, {"e", "jackson"}});
    const auto speakers = cyxwiz::SpeakerNames(manifest, {0, 1, 2, 3});
    Check(speakers == std::vector<std::string>{"george", "lucas", "theo"}, "the Train speakers by name: george, lucas, theo");
    Check(cyxwiz::SpeakerNames(manifest, {3, 2, 1, 0}) == speakers, "the rows in another order: the same names");
    Check(cyxwiz::SpeakerIds(manifest, {0, 1, 4}, speakers) == std::vector<int32_t>{2, 0, -1},
          "ids by their place; a speaker only in another part is -1");
}

void TestDurationsSum() {
    std::cout << "durations against the Mel frames\n";
    using V = std::vector<int32_t>;
    Check(cyxwiz::FitSpeechDurations({3, 4, 1}, 6) == V{3, 3, 0},
          "2 too many, the last token 1: it goes to 0 and the one before gives the rest");
    Check(cyxwiz::FitSpeechDurations({1, 0, 0}, 0) == V{0, 0, 0}, "past tokens of 0 to the first; never below 0");
    Check(cyxwiz::FitSpeechDurations({3, 4, 5}, 14) == V{3, 4, 7}, "2 too few: the last token takes them");
    Check(cyxwiz::FitSpeechDurations({3, 4, 5}, 11) == V{3, 4, 4}, "1 too many: from the last token");
    Check(cyxwiz::FitSpeechDurations({3, 4, 5}, 12) == V{3, 4, 5}, "the same sum: unchanged");
    Check(!cyxwiz::FitSpeechDurations({3, 4, 5}, 15) && !cyxwiz::FitSpeechDurations({3, 4, 5}, 9),
          "3 frames off either way: not fitted");

    cyxwiz::audio::AudioFeatureSpec spec;
    spec.sample_rate = 8000;
    spec.n_fft = 256;
    spec.hop_length = 64;
    auto manifest = Texts({{"ab", "a"}, {"cd", "a"}, {"ef", "a"}});
    const int64_t frames = cyxwiz::audio::FrameCount(spec, 8000);  // 1 s at 8 kHz
    manifest.rows[0].durations = {60, static_cast<double>(frames - 61)};  // 1 frame short: fitted
    manifest.rows[1].durations = {60, static_cast<double>(frames - 57)};  // 3 too many
    Check(frames == 126 && cyxwiz::SpeechDurationsRefusal(manifest, {0, 2}, {frames, frames}, {}, spec.HopLength(), 8000).empty(),
          "1 frame off and a row without durations: read");
    const std::string refused = cyxwiz::SpeechDurationsRefusal(manifest, {0, 1, 2}, {frames, frames, frames}, {}, spec.HopLength(), 8000);
    Check(Has(refused, "1 recording has durations more than 2 frames from their Mel frames (hop 64 samples at 8000 Hz)") &&
              Has(refused, "line 3 ('wavs/1.wav'): 129 frames of durations for 126"),
          "3 off: refused naming the line, both numbers and the hop: " + refused);
    // The frames are the caller's (a batcher's prepared set), not worked out
    // again from the recording.
    Check(cyxwiz::SpeechDurationsRefusal(manifest, {1}, {frames + 3}, {}, spec.HopLength(), 8000).empty(),
          "the frames given are the ones the durations are held against");
    Check(Has(ThrownBy([&] { (void)cyxwiz::SpeechDurationsRefusal(manifest, {0, 1}, {frames}, {}, spec.HopLength(), 8000); }),
              "1 frame counts for 2 rows"),
          "a frame count missing for a row is an error");
}

void TestDurationsCount() {
    std::cout << "durations in another unit, against NumPy\n";
    using Unit = cyxwiz::AudioDurationsUnit;
    const fs::path file = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
                          "speech_durations_numpy.json";
    std::ifstream in(file);
    Check(in.good(), "the fixture speech_durations_numpy.json is there");
    if (!in.good()) return;
    const nlohmann::json f = nlohmann::json::parse(in);
    std::cout << "    " << f.at("summary").get<std::string>() << "\n";
    std::map<std::string, size_t> cells;
    std::string fault;
    for (const auto& c : f.at("cases")) {
        cyxwiz::AudioDurationsCount count;
        const std::string unit = c.at("unit").get<std::string>();
        if (!cyxwiz::ReadAudioDurationsUnit(unit, count.unit)) fault = "no unit " + unit;
        if (count.unit == Unit::Frames) {
            count.hop = c.at("hop").get<int>();
            count.rate = c.at("rate").get<int>();
        }
        const auto read = cyxwiz::ParseSpeechDurations(c.at("cell").get<std::string>(), count.unit);
        if (!read || cyxwiz::SpeechDurationsToMelFrames(*read, count, c.at("mel_hop").get<int>(), c.at("mel_rate").get<int>()) !=
                         c.at("mel_frames").get<std::vector<int32_t>>())
            fault = unit + ", hop " + c.at("mel_hop").dump() + ": " + c.at("cell").get<std::string>().substr(0, 60);
        ++cells[unit];
    }
    Check(fault.empty() && cells["frames"] > 0 && cells["seconds"] > 0 && cells["milliseconds"] > 0,
          "every cell gives NumPy's Mel frames" + (fault.empty() ? std::string() : " (" + fault + ")"));

    using V = std::vector<int32_t>;
    Check(cyxwiz::SpeechDurationsToMelFrames({3, 0, 2147483647}, {}, 64, 8000) == V{3, 0, 2147483647},
          "Mel frames are taken as they are");
    Check(cyxwiz::SpeechDurationsToMelFrames({2147483647, 1}, {Unit::Seconds}, 1, 384000).front() == 2147483647,
          "a number no recording is as long as stays a number (its row is refused)");
    Check(!ThrownBy([] { (void)cyxwiz::SpeechDurationsToMelFrames({1}, {Unit::Frames, 0, 22050}, 64, 8000); }).empty(),
          "a hop of 0 is an error");

    // Three rows whose durations were made at 256 samples and 22050 Hz, for a
    // Mel of 128 samples at 8000 Hz.
    cyxwiz::audio::AudioFeatureSpec spec;
    spec.sample_rate = 8000;
    spec.n_fft = 256;
    spec.hop_length = 128;
    auto manifest = Texts({{"abc", "a"}, {"de", "a"}, {"fgh", "a"}});
    manifest.rows[0].durations = {40, 30, 17};  // 87 -> 63.13
    manifest.rows[1].durations = {50, 37};
    manifest.rows[2].durations = {60, 1, 26};    // ends at 43.54 and 44.26: the second has 0 frames
    const std::vector<size_t> rows = {0, 1, 2};
    const std::vector<int64_t> frames = {63, 64, 63};
    const cyxwiz::AudioDurationsCount source{Unit::Frames, 256, 22050};
    const auto check = cyxwiz::CheckSpeechDurations(manifest, rows, frames, source, spec.HopLength(), 8000);
    Check(check.checked == 3 && check.off.empty() && check.moved == 1 && check.emptied == 1,
          "read as they were made: 3 add up, 1 moved, 1 character left with 0 frames (" + std::to_string(check.moved) + ", " +
              std::to_string(check.emptied) + ")");
    const auto wrong = cyxwiz::CheckSpeechDurations(manifest, rows, frames, {}, spec.HopLength(), 8000);
    Check(wrong.off.size() == 3 && wrong.off[0].sum == 87 && wrong.off[0].frames == 63 && wrong.moved == 0,
          "read as Mel frames: all three are off");
    const std::string as_mel = cyxwiz::SpeechDurationsRefusal(manifest, rows, frames, {}, spec.HopLength(), 8000);
    Check(Has(as_mel, "3 recordings have durations more than 2 frames") && Has(as_mel, "87 frames of durations for 63") &&
              Has(as_mel, "say what they are counted in"),
          "refused, and where to say it: " + as_mel);
    const std::string as_ms = cyxwiz::SpeechDurationsRefusal(manifest, rows, frames, {Unit::Milliseconds}, spec.HopLength(), 8000);
    Check(Has(as_ms, "durations, read as milliseconds, more than 2 frames"), "the unit they were read in: " + as_ms);
    Check(Has(cyxwiz::SpeechDurationsRefusal(manifest, rows, frames, {Unit::Frames, 64, 16000}, spec.HopLength(), 8000),
              "read as 64-sample frames at 16000 Hz,"),
          "the hop and rate they were read at");
    const auto suggested = cyxwiz::SuggestSpeechDurationsCount(manifest, rows, frames, spec.HopLength(), 8000);
    Check(suggested && *suggested == source, "the common hop and rate at which every row adds up is found: " +
                                                 (suggested ? cyxwiz::AudioDurationsCountText(*suggested) : "none"));
    manifest.rows[1].durations = {500, 37};
    Check(!cyxwiz::SuggestSpeechDurationsCount(manifest, rows, frames, spec.HopLength(), 8000), "one row that fits none: no hint");
    manifest.rows[1].durations = {50.5, 36.5};
    Check(!cyxwiz::SuggestSpeechDurationsCount(manifest, rows, frames, spec.HopLength(), 8000), "numbers that are not whole: no hint");
}

// The start of a file as the Data Input's pickers read it, and the columns
// the roles are found in, as the listing finds them.
void TestHead(const fs::path& root) {
    std::cout << "the start of a paired speech file, for the column pickers\n";
    const fs::path folder = root / "head";
    using R = cyxwiz::PairedSpeechRole;
    // LJSpeech's shape: pipes, no header, a quote character inside a text.
    WriteBytes(folder / "metadata.csv", Lines({"LJ001-0001|Printing, in the \"only\" sense|printing in the only sense",
                                               "LJ001-0002|in being comparatively modern.|in being comparatively modern."},
                                              "\n"));
    const auto plain = cyxwiz::ReadPairedSpeechHead(folder / "metadata.csv", '\0', true, '"', 5);
    Check(plain.error.empty() && plain.delimiter == '|' && plain.columns.size() == 3 && plain.rows.size() == 1 &&
              plain.first_line.rfind("LJ001-0001|Printing", 0) == 0,
          "the pipe is found; read with a header, its first line is the header: " + std::string(1, plain.delimiter));
    const auto lj = cyxwiz::ReadPairedSpeechHead(folder / "metadata.csv", '|', false, '\0', 5);
    Check(lj.error.empty() && lj.columns == std::vector<std::string>{"column 1", "column 2", "column 3"} &&
              lj.rows.size() == 2 && lj.rows[0].size() == 3 && lj.rows[0][1] == "Printing, in the \"only\" sense",
          "no header, no quote: columns 1 to 3, the first line a row, a quote kept as text");
    Check(cyxwiz::FindPairedSpeechColumn(lj.columns, R::Audio, {}) == 0 &&
              cyxwiz::FindPairedSpeechColumn(lj.columns, R::Text, {}) == -1 &&
              cyxwiz::FindPairedSpeechColumn(lj.columns, R::Text, "column 3") == 2,
          "no header: the audio from column 1, the text only when picked");
    const auto two = cyxwiz::ReadPairedSpeechHead(folder / "metadata.csv", '|', false, '\0', 1);
    Check(two.rows.size() == 1, "rows: at most the count asked");

    WriteBytes(folder / "named.csv", Lines({"Speaker_ID,Transcription,Path,notes", "ann,hello,wavs/0.wav,x"}, "\r\n"));
    const auto named = cyxwiz::ReadPairedSpeechHead(folder / "named.csv", '\0', true, '"', 5);
    Check(named.delimiter == ',' && named.columns == std::vector<std::string>{"Speaker_ID", "Transcription", "Path", "notes"},
          "a header's names, as written");
    Check(cyxwiz::FindPairedSpeechColumn(named.columns, R::Audio, {}) == 2 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Text, {}) == 1 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Speaker, {}) == 0 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Durations, {}) == -1 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Group, {}) == -1,
          "found by name in any case: path, transcription, speaker_id; no durations; a group only when picked");
    Check(cyxwiz::FindPairedSpeechColumn(named.columns, R::Text, "sentence") == -1 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Group, "notes") == 3,
          "a picked name: its column, or -1 when the file has none");

    WriteBytes(folder / "wide.csv", std::string("\xFF\xFE" "f\0i\0l\0e\0", 10));
    Check(Has(cyxwiz::ReadPairedSpeechHead(folder / "wide.csv", '\0', true, '"', 5).error, "UTF-16"),
          "a UTF-16 file: the reason, as the listing says it");
    Check(Has(cyxwiz::ReadPairedSpeechHead(folder / "none.csv", '\0', true, '"', 5).error, "cannot be opened"),
          "a file that is not there: the reason");
}

// Tab-separated: only the line end comes off a line, so an empty cell at
// either end stays a cell; the cells are trimmed one by one.
void TestTabCells(const fs::path& root) {
    std::cout << "a tab-separated file with empty cells at the ends of its lines\n";
    const fs::path folder = root / "tabs";
    WriteClip(folder / "wavs" / "0.wav", 0);
    WriteClip(folder / "wavs" / "1.wav", 1);
    const auto load = [&](const std::string& name, const std::vector<std::string>& lines) {
        const fs::path tsv = folder / name;
        WriteBytes(tsv, Lines(lines, "\r\n"));
        return Loaded(Paired(tsv));
    };
    const auto why = [](const Entry& entry, size_t row) {
        return row < entry.manifest->rows.size() ? entry.manifest->rows[row].unusable : std::string("no such row");
    };
    // An unread notes column, empty in the last cell; a blank line and a line of tabs alone.
    const Entry notes = load("notes.tsv", {"file\ttext\tspeaker\tnotes", "wavs/0.wav\thello\tann\t", "", "\t\t\t",
                                          "wavs/1.wav\tworld\tben\tread twice"});
    const auto& rows = notes.manifest->rows;
    Check(rows.size() == 2 && rows[0].Usable() && rows[0].text == "hello" && rows[0].speaker == "ann" && rows[1].Usable() &&
              rows[1].line == 5,
          "an empty last cell of an unread column is a cell; a blank line and a line of tabs are skipped (CRLF): " +
              why(notes, 0));
    // An empty first cell keeps every cell in its column.
    const Entry first = load("first.tsv", {"notes\tfile\ttext\tspeaker", "\twavs/0.wav\thello\tann"});
    Check(first.manifest->rows.size() == 1 && first.manifest->rows[0].Usable() &&
              first.manifest->rows[0].path == "wavs/0.wav" && first.manifest->rows[0].text == "hello",
          "an empty first cell keeps the columns: " + why(first, 0));
    // The speaker column last and empty: the speaker is missing, not a field.
    WriteBytes(folder / "speaker.tsv", Lines({"file\ttext\tspeaker", "wavs/0.wav\thello\tann", "wavs/1.wav\tworld\t"}, "\r\n"));
    const Entry speaker = Loaded(Paired(folder / "speaker.tsv"));
    Check(speaker.manifest->rows.size() == 2 &&
              speaker.manifest->rows[1].unusable == "line 3: the row gives no speaker (the speaker column)",
          "an empty last speaker cell: " + why(speaker, 1));
    // A header whose last name is empty still has that column.
    const Entry header = load("header.tsv", {"file\ttext\t", "wavs/0.wav\thello\tx"});
    Check(header.manifest->rows.size() == 1 && header.manifest->rows[0].Usable() && header.manifest->rows[0].text == "hello",
          "a header whose last name is empty keeps the column: " + why(header, 0));
}

// The fixture's file as the Engine reads it, against Python on the same file.
void TestAgainstPython() {
    const fs::path fixtures = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures";
    std::ifstream in(fixtures / "data_parity_speech.json");
    Check(in.good(), "data_parity_speech.json is readable");
    if (!in.good()) return;
    const nlohmann::json f = nlohmann::json::parse(in);
    std::cout << "against Python: " << f.at("summary").get<std::string>() << " (torch "
              << f.at("torch_version").get<std::string>() << ")\n";
    Entry entry = Paired(fixtures / "data_parity" / f.at("csv").get<std::string>());
    entry.group_col = f.at("group_column").get<std::string>();
    entry.target_sr = f.at("sample_rate").get<int>();
    entry = Loaded(entry);
    const cyxwiz::AudioManifest& manifest = *entry.manifest;
    const auto files = f.at("files").get<std::vector<std::string>>();
    const auto texts = f.at("texts").get<std::vector<std::string>>();
    const auto speakers = f.at("speakers").get<std::vector<std::string>>();
    bool rows_match = manifest.rows.size() == files.size() && manifest.UsableRows().size() == files.size();
    for (size_t i = 0; rows_match && i < files.size(); ++i) {
        const auto& row = manifest.rows[i];
        rows_match = row.path == files[i] && row.text == texts[i] && row.speaker == speakers[i];
    }
    Check(rows_match, "the rows, texts (a quoted one with quotes and spaces) and speakers are the csv module's");
    if (!rows_match) return;

    const nlohmann::json& s = f.at("split");
    cyxwiz::SampleSplitSettings split{s.at("train").get<float>(), s.at("val").get<float>(), s.at("test").get<float>(),
                                      false, s.at("seed").get<uint32_t>()};
    split.shuffle = s.at("shuffle").get<bool>();
    const auto parts = cyxwiz::SplitSamples(manifest.UsableRows(), manifest.Labels(), split, manifest.Groups());
    std::vector<int> partition(files.size(), -1);
    for (const size_t r : parts.train) partition[r] = 0;
    for (const size_t r : parts.val) partition[r] = 1;
    for (const size_t r : parts.test) partition[r] = 2;
    Check(partition == f.at("partition").get<std::vector<int>>(), "the split keeps each speaker's rows in one part, as Python's");

    const cyxwiz::FittedStep step = cyxwiz::FitCharacterVocabulary(manifest, parts.train, f.at("lowercase").get<bool>(), "Speech");
    const cyxwiz::CharacterVocabulary vocabulary = cyxwiz::CharacterVocabularyOf(step);
    Check(vocabulary.tokens == f.at("tokens").get<std::vector<std::string>>(),
          "the vocabulary is Python's Counter of the Train texts, by count then character");
    std::vector<size_t> every(files.size());
    for (size_t i = 0; i < every.size(); ++i) every[i] = i;
    const auto ids = Encoded(manifest, every, vocabulary, nullptr);
    Check(ids.offsets == f.at("offsets").get<std::vector<int32_t>>() && ids.ids == f.at("ids").get<std::vector<int32_t>>(),
          "every row's ids and offsets are Python's");
    const std::vector<std::pair<std::string, const std::vector<size_t>*>> named = {
        {"train", &parts.train}, {"val", &parts.val}, {"test", &parts.test}};
    for (const auto& [part, rows] : named) {
        cyxwiz::SpeechUnknownCharacters unknown;
        (void)Encoded(manifest, *rows, vocabulary, &unknown);
        Check(unknown == f.at("unknown").at(part).get<cyxwiz::SpeechUnknownCharacters>(),
              part + ": the characters read as unknown are Python's");
    }
    const auto speaker_map = cyxwiz::SpeakerNames(manifest, parts.train);
    Check(speaker_map == f.at("speaker_map").get<std::vector<std::string>>() &&
              cyxwiz::SpeakerIds(manifest, every, speaker_map) == f.at("speaker_ids").get<std::vector<int32_t>>(),
          "the speaker map and every row's speaker id are Python's");

    // The Mel set as a run prepares it (Features, Whole: each clip's own frames).
    cyxwiz::AudioPreprocessingConfig mel;
    mel.has_feature_node = true;
    mel.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    mel.spec.sample_rate = entry.target_sr;
    mel.spec.n_fft = f.at("n_fft").get<int>();
    mel.spec.hop_length = f.at("hop").get<int>();
    mel.spec.n_mels = f.at("n_mels").get<int>();
    mel.spec.power = 2.0f;
    mel.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    mel.spec.top_db = f.at("top_db").get<float>();
    cyxwiz::PreparedAudioSpec spec;
    spec.kind = cyxwiz::PreparedAudioKindFor(entry.clip_mode, mel);
    spec.sample_rate = entry.target_sr;
    spec.clip_mode = entry.clip_mode;
    spec.clip_samples = cyxwiz::AudioSetClipSamples(entry);
    spec.features = mel;
    Check(spec.kind == cyxwiz::PreparedAudioKind::Features, "a Whole Mel set keeps features");
    const auto prepared = cyxwiz::PrepareAudioSet(entry, spec);
    Check(prepared.set != nullptr, "the Mel set is prepared: " + prepared.error);
    if (!prepared.set) return;
    const cyxwiz::PreparedAudioSet& set = *prepared.set;
    const auto frames = f.at("frames").get<std::vector<int32_t>>();
    bool shapes = set.Count() == files.size() && set.Bins() == f.at("n_mels").get<size_t>() && set.FixedFrames() == 0;
    double worst = 0.0;
    for (size_t row = 0; shapes && row < files.size(); ++row) {
        const int64_t i = set.RowOf(row);
        shapes = i >= 0 && set.Length(static_cast<size_t>(i)) == frames[row];
        if (!shapes) break;
        const auto& want = f.at("mel").at(std::to_string(row));
        const float* got = set.Values(static_cast<size_t>(i));
        shapes = want.size() == static_cast<size_t>(frames[row]) * set.Bins();
        for (size_t k = 0; shapes && k < want.size(); ++k)
            worst = std::max(worst, std::fabs(static_cast<double>(got[k]) - want[k].get<double>()));
    }
    const double tolerance = f.at("mel_tolerance").get<double>();
    std::cout << "    Mel dB: worst difference from torchaudio " << worst << " (tolerance " << tolerance << ")\n";
    Check(shapes, "each recording's own frames, [frames, mels], as torchaudio's (list rows, not padded to the longest)");
    Check(shapes && worst <= tolerance, "the Mel set's values are torchaudio's");
}

template <typename T>
std::vector<T> Read(const cyxwiz::Tensor& t) {
    const T* data = t.ReadData<T>();
    return std::vector<T>(data, data + t.NumElements());
}

template <typename T>
std::vector<T> Flat(const nlohmann::json& rows) {
    std::vector<T> out;
    for (const auto& row : rows)
        for (const auto& v : row) out.push_back(v.get<T>());
    return out;
}

// One batch against Python's: the first difference, empty when there is none.
// The Mel is compared in feature units (x = z * std + mean, Python's
// statistics): the Engine's Mel is within `tolerance` of torchaudio's, and so
// are its fitted mean and std, so a scaled value is within
// (2 + |z|) * tolerance of Python's.
std::string BatchFault(const cyxwiz::Batch& b, const nlohmann::json& want, const nlohmann::json& f,
                       const std::vector<double>& mean, const std::vector<double>& deviation, double tolerance,
                       double& worst) {
    const auto rows = want.at("rows").get<std::vector<int64_t>>();
    const size_t n = rows.size();
    if (b.row_ids != rows) return "the rows";
    if (b.last != want.at("last").get<bool>()) return "last";
    const auto* text = b.FindField(cyxwiz::kSpeechTextField);
    const auto* speaker = b.FindField(cyxwiz::kSpeechSpeakerField);
    const auto* durations = b.FindField(cyxwiz::kSpeechDurationsField);
    const auto* audio = b.FindField(cyxwiz::kSpeechAudioField);
    if (!text || !durations || !audio) return "a field is missing";
    if (speaker) return "a part for the pin that is not wired";
    const auto text_lengths = want.at("text_lengths").get<std::vector<int32_t>>();
    const size_t width = want.at("text").at(0).size();
    if (text->values.Shape() != std::vector<size_t>({n, width}) || Read<int64_t>(text->values) != Flat<int64_t>(want.at("text")))
        return "the text ids";
    if (Read<int32_t>(text->lengths) != text_lengths) return "the text lengths";
    if (durations->values.Shape() != std::vector<size_t>({n, width}) ||
        Read<int32_t>(durations->values) != Flat<int32_t>(want.at("durations")))
        return "the durations";
    if (Read<int32_t>(durations->lengths) != text_lengths) return "the durations' lengths";
    const auto audio_lengths = want.at("audio_lengths").get<std::vector<int32_t>>();
    if (Read<int32_t>(audio->lengths) != audio_lengths) return "the audio lengths";
    const size_t frames = static_cast<size_t>(*std::max_element(audio_lengths.begin(), audio_lengths.end()));
    const size_t bins = mean.size();
    if (audio->values.Shape() != std::vector<size_t>({n, frames, bins})) return "the audio's shape";
    const auto values = Read<float>(audio->values);
    for (size_t i = 0; i < n; ++i) {
        const auto& mel = f.at("mel").at(std::to_string(rows[i]));
        for (size_t t = 0; t < frames; ++t)
            for (size_t k = 0; k < bins; ++k) {
                const float got = values[(i * frames + t) * bins + k];
                if (static_cast<int32_t>(t) >= audio_lengths[i]) {
                    if (got != 0.0f) return "row " + std::to_string(rows[i]) + ": the audio padding is not 0";
                    continue;
                }
                const double z = (mel[t * bins + k].get<double>() - mean[k]) / deviation[k];
                const double off = std::fabs(static_cast<double>(got) - z) * deviation[k] / ((2.0 + std::fabs(z)) * tolerance);
                worst = std::max(worst, off);
                if (!(off <= 1.0)) return "row " + std::to_string(rows[i]) + ": a scaled Mel value";
            }
    }
    return {};
}

// RecordingsBatcher on the fixture's file, against the batches Python works out.
void TestBatchesAgainstPython() {
    const fs::path fixtures = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures";
    std::ifstream in(fixtures / "data_parity_speech.json");
    if (!in.good()) return;  // TestAgainstPython has said so
    const nlohmann::json f = nlohmann::json::parse(in);
    std::cout << "batches against Python\n";
    Entry entry = Paired(fixtures / "data_parity" / f.at("csv").get<std::string>());
    entry.group_col = f.at("group_column").get<std::string>();
    entry.durations_col = f.at("durations_column").get<std::string>();
    entry.durations_mode = cyxwiz::AudioDurationsMode::Column;
    entry.target_sr = f.at("sample_rate").get<int>();
    entry = Loaded(entry);
    bool durations_read = entry.manifest->rows.size() == f.at("durations").size();
    for (size_t i = 0; durations_read && i < entry.manifest->rows.size(); ++i)
        durations_read = entry.manifest->rows[i].durations == f.at("durations").at(i).get<std::vector<double>>();
    Check(durations_read, "the durations column is read as the csv module reads it");
    if (!durations_read) return;

    cyxwiz::AudioPreprocessingConfig mel;
    mel.has_feature_node = true;
    mel.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    mel.spec.sample_rate = entry.target_sr;
    mel.spec.n_fft = f.at("n_fft").get<int>();
    mel.spec.hop_length = f.at("hop").get<int>();
    mel.spec.n_mels = f.at("n_mels").get<int>();
    mel.spec.power = 2.0f;
    mel.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    mel.spec.top_db = f.at("top_db").get<float>();
    const nlohmann::json& s = f.at("split");
    cyxwiz::SampleSplitSettings split{s.at("train").get<float>(), s.at("val").get<float>(), s.at("test").get<float>(),
                                      false, s.at("seed").get<uint32_t>()};
    split.shuffle = s.at("shuffle").get<bool>();
    const nlohmann::json& batching = f.at("batching");
    const auto loader_seed = batching.at("loader_seed").get<uint64_t>();
    const double tolerance = f.at("mel_tolerance").get<double>();
    const auto mean = f.at("per_bin").at("mean").get<std::vector<double>>();
    const auto deviation = f.at("per_bin").at("std").get<std::vector<double>>();

    for (const auto& [name, c] : batching.at("cases").items()) {
        const bool drop_last = c.at("drop_last").get<bool>();
        cyxwiz::test::RecordingsRun run{mel, batching.at("batch_size").get<int>(), split, true, static_cast<uint32_t>(loader_seed)};
        run.normalize = "per_bin";
        // Each speaker's recordings are in one part, so no Validation row has a
        // speaker of Train's: that pin can only stay unwired.
        const std::string unseen = ThrownBy([&] { (void)cyxwiz::test::RecordingsOf(entry, run)->PrepareFittedSteps({}, true); });
        Check(Has(unseen, "Pin 'speaker'") && Has(unseen, "hold values the Train rows do not have"),
              "the speaker pin wired is refused, naming the first one: " + unseen);
        run.wired = {cyxwiz::kSpeechTextField, cyxwiz::kSpeechAudioField, cyxwiz::kSpeechDurationsField};
        const auto made = cyxwiz::test::RecordingsOf(entry, run);
        cyxwiz::RecordingsBatcher& batcher = *made;
        batcher.SetDropLast(drop_last);
        const auto steps = batcher.PrepareFittedSteps({}, true);
        if (!drop_last) {
            const cyxwiz::AudioBinStatistics fitted = cyxwiz::AudioBinStatisticsOf(*cyxwiz::FindFittedStep(steps, cyxwiz::kAudioBinStatistics));
            double off = 0.0;
            bool same_size = fitted.mean.size() == mean.size() && fitted.std.size() == deviation.size();
            for (size_t k = 0; same_size && k < mean.size(); ++k)
                off = std::max({off, std::fabs(fitted.mean[k] - mean[k]), std::fabs(fitted.std[k] - deviation[k])});
            std::cout << "    per-bin statistics: worst difference from Python " << off << " (tolerance " << tolerance
                      << ")\n";
            Check(same_size && off <= tolerance && fitted.frames == f.at("per_bin").at("frames").get<size_t>(),
                  "the per-bin statistics are the mean and std of the Train rows' real frames, as Python's");
        }
        double worst = 0.0;
        std::string fault;
        size_t compared = 0;
        const auto pass = [&](const nlohmann::json& want, const std::string& what) {
            const size_t batches = batcher.GetNumBatches();
            size_t served = 0;
            while (!batcher.IsEpochComplete() && fault.empty()) {
                const cyxwiz::Batch b = batcher.GetNextBatch();
                if (b.size == 0) break;
                if (served >= want.size()) {
                    fault = what + ": a batch more than Python's";
                    break;
                }
                const std::string why = BatchFault(b, want.at(served), f, mean, deviation, tolerance, worst);
                if (!why.empty()) fault = what + ", batch " + std::to_string(served + 1) + ": " + why;
                ++served;
                ++compared;
            }
            if (fault.empty() && (served != want.size() || batches != want.size()))
                fault = what + ": " + std::to_string(served) + " batches served and " + std::to_string(batches) +
                        " counted, Python's " + std::to_string(want.size());
        };
        batcher.SetPhase(cyxwiz::BatcherPhase::Train);
        for (int epoch = 1; epoch <= batching.at("epochs").get<int>(); ++epoch) {
            batcher.BeginEpoch(cyxwiz::TrainingEpochSeed(loader_seed, epoch));
            pass(c.at("train").at(static_cast<size_t>(epoch - 1)), "Train epoch " + std::to_string(epoch));
        }
        for (const auto& [phase, part] : {std::pair{cyxwiz::BatcherPhase::Val, "val"}, std::pair{cyxwiz::BatcherPhase::Test, "test"}}) {
            batcher.SetPhase(phase);
            batcher.Reset();
            pass(c.at(part), part);
        }
        std::cout << "    " << name << ": " << compared << " batches, the Mel's worst difference " << worst
                  << " of the tolerance\n";
        Check(fault.empty(), name + ": every batch of Train epochs 1-2, Validation and Test is Python's, field by field" +
                                 (fault.empty() ? std::string() : " (" + fault + ")"));
    }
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
        TestTabCells(root);
        TestHead(root);
        TestVocabulary();
    TestAsTheTokenizer();
        TestSpeakers();
        TestDurationsSum();
        TestDurationsCount();
        TestAgainstPython();
        TestBatchesAgainstPython();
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
