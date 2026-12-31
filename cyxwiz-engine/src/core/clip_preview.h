#pragma once

// A recording as the Asset Browser shows it: its facts, its first minute of
// sound to play and draw, and a Mel of it. Read and computed off the UI thread
// (gui/clip_view.h); no ImGui here.

#include "graph_compiler.h"
#include "graph_model.h"
#include "sound_presentation.h"

#include <cyxwiz/audio_processing.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace af {
class array;
}

namespace cyxwiz::clip {

// A recording a window was given (Clean a Recording), by its header alone: no
// sound is decoded.
struct Recording {
    std::filesystem::path file;
    std::string error;    // why it cannot be read, with the way out; the rest but `file` and `name` is empty then
    std::string name;     // the file's
    std::string facts;    // "2.63 s · 48000 Hz · stereo"; one channel, and a length the header does not say, are left out
    AudioFileHeader header;
    double Seconds() const {  // below 0: the header does not say
        return header.frames >= 0 && header.sample_rate > 0 ? static_cast<double>(header.frames) / header.sample_rate
                                                            : -1.0;
    }
};
// Never throws.
Recording ReadRecording(const std::filesystem::path& file);

// The most of a recording that is decoded, drawn and played.
inline constexpr int kShownSeconds = 60;

struct Sound {
    std::string error;  // why there is nothing to show; the rest is empty then
    AudioFileHeader header;
    std::shared_ptr<const std::vector<float>> samples;  // one channel, at the file's rate
    int sample_rate = 0;
    bool cut = false;  // the file goes on after the samples
    WaveformPeaks peaks;
    std::string length, format, level;  // "0.80 s · 6,405 samples", "WAV · 8000 Hz · mono · 16-bit", LevelText's
    double Seconds() const {
        return sample_rate > 0 && samples ? static_cast<double>(samples->size()) / sample_rate : 0.0;
    }
};
// Never throws: a file that cannot be read gives `error`.
Sound ReadSound(const std::filesystem::path& file);

// The Mel Spectrogram node of the open graph, for the Mel as the model gets it.
struct GraphMel {
    std::string node, graph;  // their names; `graph` may be empty
    AudioPreprocessingConfig config;
    int sample_rate = 0;      // the Data Input's; 0: each file's own
    std::string error;        // why the node's settings cannot be used
    std::string key;          // of all of the above: another key, another Mel
};
// The first Mel Spectrogram after a Data Input; nullopt when there is none.
std::optional<GraphMel> FindGraphMel(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                     const std::string& graph_name);

struct Mel {
    std::string error;    // why there is no picture
    MelPicture picture;
    std::string caption;  // what it was made with, and its frames
};
// A view of more detail than most models use: frames of about 32 ms, four to
// a frame's length, 40 HTK bands, 80 dB.
audio::AudioFeatureSpec FinerSpec(int sample_rate);
// On the calling thread's device. Never throws.
Mel FinerMel(const Sound& sound);
Mel MelOfGraph(const Sound& sound, const GraphMel& graph);

// What a graph's feature node gives of `samples` at the set's rate, before any
// Normalize: (bins, frames) on the calling thread's device, as a batch of this
// one clip. Throws, saying which setting is wrong.
af::array FeaturesOf(const std::vector<float>& samples, int sample_rate, const AudioPreprocessingConfig& config);
// Of (bins, frames), or of several side by side in one scale.
MelPicture FeaturePictureOf(const af::array& values);

}  // namespace cyxwiz::clip
