#pragma once

// What the audio screens say (TOFIX251 251.7, mockup M1), without ImGui: the
// Data Input's audio options (the format table, the set's summary, the clip
// mode's text and the frames the feature node gives), the "What it does" rows
// of a Spectrogram, Mel Spectrogram, MFCC or Normalize node in Properties, and
// Normalize's statistics with the state of its per-bin statistics. The screens
// draw these strings; tests/test_audio_input_presentation checks them.

#include "audio_clip_mode.h"
#include "fitted_step.h"
#include "graph_compiler.h"

#include <cstddef>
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
// (`feature` filled), or a feature node whose settings are wrong.
enum class FeatureAfterInput { None, Feature, Invalid };
FeatureAfterInput FindFeatureAfterInput(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                        int input_id, AudioPreprocessingConfig& feature);

// "Mel Spectrogram \xC2\xB7 40 mel bins, n_fft 512, hop 256, dB": the Data Input's
// Features row.
std::string FeatureFacts(const AudioPreprocessingConfig& feature);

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
// elsewhere); empty for any other node. `compiled`: the graph's configuration when it
// compiles (frames at the clips' length, the rate).
struct Row {
    std::string label;
    std::string value;
};
std::vector<Row> WhatItDoes(const ::gui::MLNode& node, const TrainingConfiguration* compiled);

}  // namespace cyxwiz::audio_input_view
