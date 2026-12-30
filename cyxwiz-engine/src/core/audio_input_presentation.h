#pragma once

// What the audio screens say (TOFIX251 251.7, mockup M1), without ImGui: the
// Data Input's audio options (the format table, the set's summary, the clip
// mode's text and the frames the feature node gives), the "What it does" rows
// of a Spectrogram, Mel Spectrogram, MFCC or Normalize node in Properties, and
// Normalize's statistics with the state of its per-bin statistics, and the
// paired speech use of a table file (TOFIX251 251.11, mockup M2): its saved
// settings, column pickers, checks, speakers, vocabulary and parts. The screens
// draw these strings; tests/test_audio_input_presentation checks them.

#include "audio_clip_list.h"
#include "audio_clip_mode.h"
#include "audio_manifest.h"
#include "data_registry.h"
#include "fitted_step.h"
#include "graph_compiler.h"

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace gui {
struct MLNode;
struct NodeLink;
}

namespace cyxwiz {
struct SampleSplitSettings;
}

namespace cyxwiz::audio_input_view {

// One chip of the format table: every type the Engine reads, and a type it
// does not read when the folder holds files of it.
struct FormatChip {
    std::string name;   // "WAV", "MP3", "M4A"
    bool read = false;
    size_t files = 0;   // of this type in the set (0: none, or not listed yet)
    std::string text;   // "WAV \xC2\xB7 400 files", "FLAC", "M4A: not read \xC2\xB7 3 files"
};
std::vector<FormatChip> FormatChips(const std::vector<std::string>& paths);

// The loaded set: its usable recordings' lengths, at the file's own rate.
struct SetFacts {
    std::vector<double> seconds;
    size_t classes = 0;
    int sample_rate = 0;  // the rate every clip is read at
};
// "400 clips \xC2\xB7 10 classes \xC2\xB7 8000 Hz mono \xC2\xB7 0.19 to 1.31 s, mean 0.48 s \xC2\xB7 193.5 s in all"
std::string SummaryText(const SetFacts& facts);
size_t LongerThan(const SetFacts& facts, double seconds);

// The clip options as M1 draws them.
struct ClipView {
    bool shows_length = true;  // Head, Centre, Random: the length cap is typed
    std::string length_note;   // "seconds \xC2\xB7 6 of 400 clips are longer"
    std::string mode_text;     // what the mode does, one or more lines
    std::string frame_text;    // what the model reads: the feature node's frames, or the raw waveform
};
// `facts` null: the set is not loaded yet. `feature` null: not known (a
// feature node whose settings are wrong); a feature with has_feature_node
// false: no feature node after the input, the model reads the raw waveform.
ClipView MakeClipView(AudioClipMode mode, double cap_seconds, int sample_rate, const SetFacts* facts,
                      const AudioPreprocessingConfig* feature);
inline constexpr const char* kClipModeLabels[] = {"Head", "Centre", "Random (Train)", "Whole clip"};

// The first Spectrogram, Mel Spectrogram or MFCC after the input, read as the
// compiler reads it: none (the model reads the raw waveform), a feature node
// (`feature` filled), or a feature node whose settings are wrong. `node_id`
// (may be null): that node's id, -1 for none. Recordings: the Data Input feeds an Audio Augmentation's Noise or Rooms pin
// alone, and no model reads its recordings as clips.
enum class FeatureAfterInput { None, Feature, Invalid, Recordings };
FeatureAfterInput FindFeatureAfterInput(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                        int input_id, AudioPreprocessingConfig& feature, int* node_id = nullptr);
// What the found feature node's words depend on (what was found, the node and
// every parameter of it), for a view that is worked out once per change, not
// at the screen's rate.
std::string FeatureNodeKey(const std::vector<::gui::MLNode>& nodes, FeatureAfterInput found, int node_id);

// "Mel Spectrogram \xC2\xB7 40 mel bins, n_fft 512, hop 256, dB": the Data Input's
// Features row.
std::string FeatureFacts(const AudioPreprocessingConfig& feature);

// "The model reads 82 values per frame: 80 Mel bands and 2 extra values.":
// under a feature node's Extra values per frame.
std::string FrameValuesLine(const AudioPreprocessingConfig& feature);

// Normalize's statistics, in the order Properties lists them.
struct StatisticsChoice {
    std::string word;   // the node's `statistics` value
    std::string label;
    std::string hint;
};
const std::vector<StatisticsChoice>& StatisticsChoices();
// "per bin, fitted on the Train clips": the Data Input's Scaling row.
std::string ScalingFacts(const std::string& statistics);
// The box under the choices. `fitted`: the per-bin statistics the model in use
// keeps for this node (null: none yet); `bins`: the features' rows when the
// graph compiles (0: not known).
std::string StatisticsState(const std::string& statistics, const FittedStep* fitted, size_t bins);
std::string NormalizeState(const std::string& statistics, const std::string& node,
                           const TrainingConfiguration* trained, size_t bins);

// The "What it does" rows of an audio feature node, Normalize, Global Avg Pool
// or Global Max Pool (what it pools and whether it reads each row's length),
// the Conv1D section's layers, a Batch Norm inside that section (none
// elsewhere), a Mel to Audio node, a Data Loader that gives a paired speech set's parts (one row
// per part pin, labelled by the pin: PairedPinRows), a paired speech Data
// Input with the canvas (one row, Parts: the Data Loader its parts leave by,
// or how to get one); empty for any other node. `compiled`: the graph's
// configuration when it compiles (frames at the clips' length, the rate).
// `nodes` and `links`: the canvas, for what a pin is wired to (null: not
// said).
struct Row {
    std::string label;
    std::string value;
};
std::vector<Row> WhatItDoes(const ::gui::MLNode& node, const TrainingConfiguration* compiled,
                            const std::vector<::gui::MLNode>* nodes = nullptr,
                            const std::vector<::gui::NodeLink>* links = nullptr);

// --- Paired speech: a table file of recordings with their text ----------

// What the Data Input saves for it. Empty column names: found by their names
// (ListAudioClips), the group: none. delimiter '\0': the file's own.
struct PairedSpeechSettings {
    std::string audio_column, text_column, speaker_column, group_column, durations_column;
    AudioDurationsMode durations = AudioDurationsMode::Align;
    AudioDurationsCount durations_count;  // what the column's numbers count
    bool lowercase = true;
    char delimiter = '\0';
    bool has_header = true;
    char quote = '"';
    bool operator==(const PairedSpeechSettings&) const = default;
};
using Parameters = std::map<std::string, std::string>;
// The node's file_category is "paired_speech".
bool IsPairedSpeech(const Parameters& params);
// The node's keys: audio_filename_col, audio_text_col, audio_speaker_col,
// audio_group_col, audio_durations ("align" or "column"), audio_durations_col,
// audio_durations_unit ("mel_frames", "frames", "seconds", "milliseconds"),
// audio_durations_hop and audio_durations_rate ("" unless "frames"),
// audio_lowercase, delimiter ("": the file's own), has_header, quote_char
// ("": none). A key that is not there keeps the default; Write then Read
// gives the same settings.
PairedSpeechSettings ReadPairedSpeechSettings(const Parameters& params);
void WritePairedSpeechSettings(const PairedSpeechSettings& settings, Parameters& params);
// The keys only paired speech writes: erased when the node is used another way.
const std::vector<std::string>& PairedSpeechOnlyKeys();

// The delimiter choices, in order, and the delimiter of each.
inline constexpr const char* kPairedDelimiterLabels[] = {"From the file", "Comma", "Tab", "Semicolon", "Pipe"};
int PairedDelimiterIndex(char delimiter);
char PairedDelimiterAt(int index);
inline constexpr const char* kPairedDurationsLabels[] = {"Align in the Engine", "From a column"};
inline constexpr const char* kPairedCountedInLabels[] = {"This Mel's frames", "Other frames", "Seconds",
                                                         "Milliseconds"};  // AudioDurationsUnit's order

enum class Tone { Plain, Ok, Warning, Error };

// One column picker: the label, what the picker shows, its choices (the
// file's columns, without a header "column 2 \xC2\xB7 <its first cell>"; the
// first choice, value "", is "Find by name" or, for the group, "None"), and
// the line under it.
struct ColumnChoice {
    std::string value;
    std::string label;
};
struct PairedColumnRow {
    PairedSpeechRole role = PairedSpeechRole::Audio;
    std::string label;
    std::string shown;
    std::vector<ColumnChoice> choices;
    std::string note;
    Tone tone = Tone::Plain;
};
// Audio, Text, Speaker, Group and Durations, from the file's start as read
// with the settings.
std::vector<PairedColumnRow> PairedColumnRows(const PairedSpeechHead& head, const PairedSpeechSettings& settings);

// A file whose first line, split at its pipes, is 2 or 3 cells (an id without
// spaces first) and names no text column: LJSpeech's metadata.csv (no header,
// quotes are text, the text in its last column), whatever delimiter its first
// line suggests (its commas can outnumber its pipes). The number of its
// columns (0: not that shape, or already read so) and the hint naming it; the
// settings are only changed when the user takes them.
size_t PairedLjSpeechColumns(const PairedSpeechHead& head, const PairedSpeechSettings& settings);
std::string PairedLjSpeechHint(const PairedSpeechHead& head, const PairedSpeechSettings& settings);
PairedSpeechSettings WithLjSpeechSettings(PairedSpeechSettings settings, size_t columns);

// Durations: what the chosen way means. Align says a Monotonic Alignment node
// in the graph finds them while training, so the durations pin gives nothing.
std::string PairedDurationsText(const PairedSpeechSettings& settings);
// "11.61 ms": how long one frame of `hop` samples at `rate` lasts.
std::string FrameLengthText(int hop, int rate);

// After Apply: "Checked: 398 of 400 rows usable", the checks with their
// counts (and the first row each one left out), and the note under them.
struct CheckRow {
    std::string label;
    std::string value;
    std::string example;  // the first row it left out, with its reason
    Tone tone = Tone::Plain;
};
struct PairedChecks {
    std::string headline;
    std::vector<CheckRow> rows;
    std::string note;
};
PairedChecks MakePairedChecks(const AudioManifest& manifest, const PairedSpeechSettings& settings);
inline constexpr const char* kPairedNotChecked =
    "Not checked yet: Apply reads every row and opens each recording.";

// What a registered paired speech set was read with: its file, settings and
// rate. The loaded set's checks, facts, vocabulary, parts and Mel frames are
// worked out with these, never with the dialog's current choices, which
// Apply has not read yet.
struct PairedLoadedSet {
    std::string file;
    PairedSpeechSettings settings;
    int sample_rate = 0;
};
PairedLoadedSet PairedSettingsOf(const DataRegistry::AudioDatasetEntry& entry);
// Empty when `now` reads the rows as `loaded` was read; else one line saying
// Apply reads them again. Compared: the file, every column, the durations (its
// column only when read from one), delimiter, header, quotes, the sample rate
// and lower case (the set keeps it: the vocabulary is fitted with it).
std::string PairedReadAgainText(const PairedLoadedSet& loaded, const PairedLoadedSet& now);
inline constexpr const char* kPairedReadAgain = "Settings changed since these rows were read: Apply reads them again.";

// "400 utterances \xC2\xB7 4 speakers \xC2\xB7 193.5 s of audio \xC2\xB7 8000 Hz mono"
std::string PairedFactsText(const AudioManifest& manifest, int sample_rate);
// "15 characters, plus padding, unknown, start and end \xC2\xB7 texts of 3 to 5
// characters \xC2\xB7 fitted on the Train rows when training starts"; the
// characters by count for its hover.
std::string PairedVocabularyText(const AudioManifest& manifest, bool lowercase);
std::string PairedCharactersText(const AudioManifest& manifest, bool lowercase);

// The usable rows' speakers in name order: rows and seconds ("100 \xC2\xB7 51.5 s").
struct SpeakerChip {
    std::string name;
    std::string count;
};
std::vector<SpeakerChip> PairedSpeakers(const AudioManifest& manifest);
std::string PairedSpeakersNote(size_t speakers);

// The parts a linked Data Split gives the usable rows (its rule, its seed;
// a group column keeps a group in one part): rows and speakers each, and what
// Validation and Test hold that Train does not.
std::string PairedPartsText(const AudioManifest& manifest, const SampleSplitSettings& split, bool lowercase);

// The Mel targets: the node that makes them and the frames each recording
// gives; `warning` when there is no Mel Spectrogram after the input, or it
// is another feature node or has wrong settings.
struct MelTargets {
    std::string made_by;
    std::string frames;
    std::string warning;
};
MelTargets PairedMelTargets(FeatureAfterInput found, const AudioPreprocessingConfig& feature, const AudioManifest* manifest,
                            int sample_rate);

// The first rows: from the file's start before Apply (the picked columns),
// from the checked rows after it (file, text, speaker, length; a left-out
// row's length is its reason).
struct FirstRows {
    std::vector<std::string> columns;
    std::vector<std::vector<std::string>> rows;
};
// The loaded set's durations column against the Mel frames the feature node
// after the input gives each recording, as the run will read it (the batcher's
// own conversion, TOFIX251 251.16b): the rows of the checks, why training
// would refuse the set, a hop and rate at which every row adds up when there
// is a common one, and the first `count` rows (the file's numbers, the frames
// they become, the sum). Empty in Align mode; without a feature node its one
// check says what is missing.
struct PairedDurationsView {
    std::vector<CheckRow> checks;
    std::string refused;
    std::string hint;
    std::string use_hint;  // the button that takes it: "Use 256 at 22050"
    std::optional<AudioDurationsCount> suggested;
    FirstRows rows;
};
// Beside that button once it is taken: the loaded rows are still the old ones.
inline constexpr const char* kPairedHintTaken = "Chosen: select Apply to read the rows again.";
PairedDurationsView MakePairedDurationsView(const AudioManifest& manifest, const PairedSpeechSettings& settings,
                                            FeatureAfterInput found, const AudioPreprocessingConfig& feature,
                                            int sample_rate, size_t count);
FirstRows PairedFirstRows(const PairedSpeechHead& head, const PairedSpeechSettings& settings, const AudioManifest* manifest,
                          size_t count);

// --- The paired speech Data Loader's named pins (TOFIX251 251.13, M2) ---
// One table for the canvas, the dialog's Output pins card and Properties.

// How the canvas draws a pin's label: in the theme's text colour, or in its
// disabled text colour (the durations while Align is chosen: the pin gives
// nothing then; a Monotonic Alignment node finds them).
enum class PinLabelTone { Text, Disabled };

struct PairedPin {
    std::string name;       // the pin's name: "text"
    std::string contract;   // "Int64 [batch, tokens] + lengths", M2's words after the name
    std::string line;       // M2's card line: "text \xC2\xB7 Int64 [batch, tokens] + lengths"
    PinLabelTone tone = PinLabelTone::Text;
    std::string hover_note; // what the pin's hover adds to its contract ("" when nothing)
    bool lengths = false;   // the part carries each row's length (all but the speaker)
};
struct PairedOutputPinsView {
    std::vector<PairedPin> pins;  // text, speaker, audio, durations: the Data Loader's pins, in pin order
    std::string where;            // where the pins are: "On the right edge of the Data Loader ..."
};
// The four pins as M2's card has them; the durations' source follows the
// chosen way (Align: nothing on the pin, its label disabled; a Monotonic
// Alignment node finds them).
// `loaders`: the names of the Data Loaders the set reaches, which `where`
// names (none: "None is linked yet"); null when the canvas is not known.
PairedOutputPinsView PairedOutputPins(const PairedSpeechSettings& settings,
                                      const std::vector<std::string>* loaders = nullptr);

// The labels a node's output pins carry on its card on the canvas, in pin
// order. A Data Loader's pins follow its data, so it names each: Data and
// Labels, or a paired speech set's parts (text, speaker, audio, durations),
// these with the tone and hover note of PairedOutputPins for the settings of
// the paired speech Data Input upstream (`nodes`, `links`: the canvas). With
// none upstream the durations are plain and their hover says so. Any other
// node: none (empty).
struct CanvasPinLabel {
    std::string text;
    PinLabelTone tone = PinLabelTone::Text;
    std::string hover_note;
};
std::vector<CanvasPinLabel> CanvasPinLabels(const ::gui::MLNode& node, const std::vector<::gui::MLNode>& nodes,
                                            const std::vector<::gui::NodeLink>& links);

// The Properties rows of a Data Loader that gives a paired speech set's
// parts, one per part pin, labelled by the pin: its contract (for the
// settings of the paired speech Data Input upstream, when the canvas is
// given), what it is wired to ("wired to Embedding (#12)", "not wired"),
// and, once the graph compiles, the layers that read its lengths ("its
// lengths read by Transformer Encoder (#14)") or that it feeds the loss's
// targets.
std::vector<Row> PairedPinRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled,
                               const std::vector<::gui::MLNode>* nodes, const std::vector<::gui::NodeLink>* links);

// A paired speech Data Input's Parts row: the Data Loaders its parts leave
// by ("text, speaker, audio and durations leave by 'Loader' (#3)"), a Data
// Loader it reaches that still gives Data and Labels and how it gives the
// parts, or, with none linked, how to link one.
Row PairedPartsRow(const ::gui::MLNode& data_input, const std::vector<::gui::MLNode>& nodes,
                   const std::vector<::gui::NodeLink>& links);

// One docs sentence for the hover of each field.
enum class PairedField {
    Use, Delimiter, Header, Quote, Audio, Text, Speaker, Group, Durations, CountedIn, Tokenizer, LowerCase, Vocabulary,
    MelTargets, Checks, Speakers, OutputPins, Parts, FirstRows
};
const char* PairedHover(PairedField field);

}  // namespace cyxwiz::audio_input_view
