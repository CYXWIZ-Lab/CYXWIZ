#pragma once

// What the audio screens say (TOFIX251 251.7, mockup M1), without ImGui: the
// Data Input's audio options (the format table, the set's summary, the clip
// mode's text and the frames the feature node gives), the "What it does" rows
// of a Spectrogram, Mel Spectrogram, MFCC or Normalize node in Properties, and
// Normalize's statistics with the state of its per-bin statistics; and a graph
// saved before a table had Sound columns, as the table it is now (TOFIX222). The
// screens draw these strings; tests/test_audio_input_presentation checks them.

#include "audio_clip_list.h"
#include "audio_clip_mode.h"
#include "audio_manifest.h"
#include "data_columns_presentation.h"
#include "data_registry.h"
#include "fitted_step.h"
#include "graph_compiler.h"

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace gui {
struct MLNode;
struct NodeLink;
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
// The same after the output pin `pin_id` of the node `from_node`: a Data Loader's
// pin that gives a Sound column.
FeatureAfterInput FindFeatureAfterPin(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links, int from_node,
                                      int pin_id, AudioPreprocessingConfig& feature, int* node_id = nullptr);
// What it makes of a Sound column, for the column's card.
data_columns_view::MadeOfSound SoundBecomes(FeatureAfterInput found, const AudioPreprocessingConfig& feature, int node_id);
// Of one that no pin of a Data Loader with a list of pins gives.
data_columns_view::MadeOfSound SoundWithoutPin();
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
// elsewhere), a Mel to Audio node; empty for any other node. `compiled`: the graph's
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

// --- Recordings with their texts, as they were saved before a table had Sound columns ---

// The settings of a Data Input whose file_category is "paired_speech". Empty
// column names: found by their names, the group: none. delimiter '\0': the
// file's own.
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
// A key that is not there keeps the default.
PairedSpeechSettings ReadPairedSpeechSettings(const Parameters& params);

// Such a node as the table it is: what the Data Input shows, and Apply saves.
struct RecordingsAsTable {
    data_columns_view::SavedColumns columns;
    char delimiter = ',';
    bool has_header = true;
    char quote = '"';
    // The column whose rows the Data Split keeps together, where a pin reads it
    // too: it is for the split's own setting. Another one has the use Group.
    std::string group;
    // Of the columns it read, by the name the old form gave them: a column of a
    // file without a header has another one in a table.
    std::map<std::string, std::string> renamed;
    std::string problem;  // not empty: the file cannot be read, and nothing else is filled

    // The file's type: one with tabs is a TSV.
    const char* Format() const { return delimiter == '\t' ? "tsv" : "csv"; }
    // A Data Loader's saved pins with the columns' names in the table. Without
    // those that read none of its columns in use, unless they are wired.
    std::string PinsOf(const std::string& pins, const std::vector<bool>& wired) const;
};
// `file`: the node's, resolved. Reads its first line.
RecordingsAsTable ReadRecordingsAsTable(const Parameters& params, const std::filesystem::path& file);
// Takes away the keys of the old form that a table does not have.
void EraseRecordingKeys(Parameters& params);

}  // namespace cyxwiz::audio_input_view
