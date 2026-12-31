#pragma once

// A trained noise removal model that cleans recordings, from its checkpoint
// folder alone (the graph, the fitted steps and the weights stored there; no
// dataset and no canvas). A recording is read and becomes the model's input as
// a clip did in training (waveform_batch.h, audio_features.h,
// audio_normalize.h), goes through the model a piece at a time (sound_pieces.h),
// and comes back sample for sample as long as it went in.
//
// How long a piece is. A model whose every layer takes any number of frames
// (GRU, LSTM, Conv1D, attention, a Dense on every frame: Compile's own check of
// Whole clips) gets pieces of kPieceSeconds, or of the length it was trained on
// when that is longer, and a shorter recording as it is. A model with a layer
// made for one number of frames (a Flatten) gets exactly the clips it was
// trained on, a last or a short one with silence after its end, as in training.
//
// Errors are std::runtime_error with what to change.

#include "audio_normalize.h"
#include "graph_compiler.h"
#include "loaded_model.h"
#include "sound_pieces.h"

#include <cyxwiz/audio_dsp.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class CheckpointView;
class IExecutableModel;

inline constexpr int kPieceSeconds = 10;

class CleanModel {
public:
    // What the checkpoint says about itself.
    struct Facts {
        std::filesystem::path checkpoint;  // the folder read (a run's best, when a run was given)
        int sample_rate = 0;               // of what it hears and gives
        // The frames its mask is for; unset: it gives the sound itself.
        std::optional<audio::AudioFeatureSpec> mask_frames;
        bool complex_mask = false;
        std::string input;                 // the feature it reads: "Spectrogram"; empty: the raw waveform
        int64_t trained_samples = 0;       // the longest clip it was trained on
        SoundPieces pieces;                // how a recording is cut
        bool any_length = true;            // false: every piece is exactly pieces.piece long
        bool zero_mean = false;            // its SI-SDR Loss takes each sound's mean off first
        // The graph's Voice Activity took silence out of the clips. A
        // recording keeps its own: the cleaned one is as long.
        bool trained_without_silence = false;
        // The graph brought its clips to this level. A recording is brought to
        // it for the model, and its cleaned sound back to the recording's own.
        std::optional<float> trained_level_db;
    };

    // Reads a checkpoint folder, or a run's best checkpoint, on the selected
    // device. Refused by name: a model that was not trained on recordings,
    // whose loss does not compare its sound with a clean one, or whose features
    // another version of the audio features made.
    static std::unique_ptr<CleanModel> Load(const std::filesystem::path& checkpoint, const ModelCancel& cancel = {},
                                            const ModelProgress& progress = {});
    ~CleanModel();
    CleanModel(const CleanModel&) = delete;
    CleanModel& operator=(const CleanModel&) = delete;

    const Facts& About() const { return facts_; }

    // `heard`, one channel at About().sample_rate, cleaned into `cleaned`, as
    // long. `pieces`: About().pieces, or others of a model that takes any
    // length. False: stopped by `cancel`, asked before each batch of pieces.
    // One call at a time.
    bool Clean(const std::vector<float>& heard, const SoundPieces& pieces, std::vector<float>& cleaned,
               const ModelCancel& cancel = {}, const ModelProgress& progress = {});

    // Makes the model's device this thread's, for what is computed on a result.
    void UseDevice() const { device_.Activate(); }

private:
    CleanModel();
    void CompileGraph(const CheckpointView& checkpoint);
    void ReadNormalize(const CheckpointView& checkpoint);
    std::vector<float> CleanPieces(const std::vector<float>& pieces, size_t count, int64_t samples);
    // `even`: the recording at the level the model's were brought to, and the
    // factor it was multiplied by; 1, and `even` untouched, without such a step.
    float LevelledForModel(const std::vector<float>& heard, std::vector<float>& even);

    Facts facts_;
    ModelDevice device_;
    TrainingConfiguration config_;
    std::unique_ptr<IExecutableModel> model_;
    AudioNormalizer normalize_;
    int64_t least_samples_ = 1;  // a shorter piece is padded with silence to it
    int64_t batch_samples_ = 0;  // the samples of a training batch
};

}  // namespace cyxwiz
