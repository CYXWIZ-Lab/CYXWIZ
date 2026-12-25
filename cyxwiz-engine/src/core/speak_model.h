#pragma once

// A trained speech model that speaks: typed text in, sound out, from its
// checkpoint folder alone (the graph, the fitted steps and the weights stored
// there; no dataset and no canvas). The part of the graph that speaks is
// speak_plan.h's; the text goes through the training's own rules
// (paired_speech_text.h), Normalize is undone beside where it is applied
// (audio_normalize.h), and the Mel becomes sound with audio::MelToAudio.
//
// Errors are std::runtime_error with what to change.

#include "graph_compiler.h"
#include "paired_speech_text.h"
#include "speak_plan.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/device.h>
#include <cyxwiz/sequential.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace af {
class array;
}

namespace cyxwiz {

class CheckpointView;
class GraphExecutableModel;
struct PitchStatistics;

// The most sound one Speak makes.
inline constexpr int kMaxSpokenSeconds = 60;
// SpeakOptions::pitch_semitones is from minus this to this.
inline constexpr float kMaxPitchShift = 12.0f;

// True: stop. Asked between the stages and before each Griffin-Lim step.
using SpeakCancel = std::function<bool()>;
// The stage in words, and its step `step` of `steps` (0 of 1 for a stage of
// one piece).
using SpeakProgress = std::function<void(const std::string& stage, int step, int steps)>;

struct SpeakOptions {
    float speed = 1.0f;  // 2: twice as fast, each character half as long
    int griffin_lim_steps = 32;
    float momentum = 0.99f;  // of Griffin-Lim, 0 .. below 1
    int refine_steps = 50;   // of the inverse mel scale
    // Added to the pitch the model predicts for every character: 12 an octave
    // up, 0 the model's own. Another value needs Facts::predicts_pitch. No
    // checkpoint sets it: Facts::start has 0.
    float pitch_semitones = 0.0f;
};

struct SpokenAudio {
    // Stopped by `cancel`: everything below but `text` and `unknown` may be empty.
    bool cancelled = false;
    std::vector<float> samples;  // one channel
    int sample_rate = 0;
    // The Mel it was made from, Normalize undone: [frames, bins], row by row,
    // in the scale the model's Mel node gives.
    std::vector<float> mel;
    size_t frames = 0, bins = 0;
    // The text as the model read it (trimmed, its case as in training), and
    // the frames each of its characters lasts.
    std::string text;
    std::vector<int32_t> frames_per_character;
    // Its characters the model never saw, spoken as unknown, by how often.
    SpeechUnknownCharacters unknown;
};

class SpeakModel {
public:
    // What the checkpoint says about itself.
    struct Facts {
        std::filesystem::path checkpoint;      // the folder read (a run's best, when a run was given)
        std::vector<std::string> speakers;     // by id; empty: the model reads no speaker
        std::vector<std::string> characters;   // the ones it was trained on
        bool lowercase = true;                 // the text's case is lowered first
        audio::AudioFeatureSpec mel;           // its sample_rate is the sound's
        std::string mel_output;                // the node that gives the Mel
        SpeakOptions start;                    // the Mel to Audio node's settings, or the defaults
        float min_speed = 0.25f, max_speed = 4.0f;
        bool predicts_pitch = false;           // a pitch per character: pitch_semitones moves the voice
        size_t max_characters = 0, max_frames = 0;  // of one Speak
    };

    // Reads a checkpoint folder, or a run's best checkpoint, on the selected
    // device. Refused by name: a model that is not speech, has no Mel Spectrogram
    // input, was made by another version of the audio features, has no Predicted
    // durations or no Predicted pitch (BuildSpeakPlan's rules), or whose
    // Normalize or Mel settings cannot be undone.
    static std::unique_ptr<SpeakModel> Load(const std::filesystem::path& checkpoint, const SpeakCancel& cancel = {},
                                            const SpeakProgress& progress = {});
    ~SpeakModel();
    SpeakModel(const SpeakModel&) = delete;
    SpeakModel& operator=(const SpeakModel&) = delete;

    const Facts& About() const { return facts_; }

    // Speaks `text` as `speaker` (one of About().speakers; may be empty when
    // there is at most one). The same model, text and options give the same
    // samples on one device. One call at a time.
    SpokenAudio Speak(const std::string& text, const std::string& speaker, const SpeakOptions& options = {},
                      const SpeakCancel& cancel = {}, const SpeakProgress& progress = {});

private:
    SpeakModel();
    void ReadPreparation(const CheckpointView& checkpoint);
    void FindLimits();
    void ActivateDevice() const;
    int64_t SpeakerId(const std::string& speaker) const;
    void SetSpeed(float speed);
    void SetPitch(float semitones, int64_t speaker);
    af::array MakeMel(const std::vector<int32_t>& ids, int64_t speaker, SpokenAudio& spoken);

    Facts facts_;
    ProcessDeviceSelection device_;
    TrainingConfiguration config_;
    SpeakPlan speak_;
    std::unique_ptr<GraphExecutableModel> model_;
    std::vector<LengthRegulatorModule*> regulators_;  // of model_, as speak_.regulators
    std::vector<float> duration_scales_;              // theirs, as the graph sets them
    std::vector<DurationAverageModule*> averages_;    // of model_, as speak_.averages
    std::unique_ptr<const PitchStatistics> pitch_scale_;  // of the pitch they give; null without them
    CharacterVocabulary vocabulary_;
    // Normalize as the run applied it; undone on the Mel.
    enum class Scaling { None, Same, PerBin } scaling_ = Scaling::None;
    float norm_mean_ = 0.0f, norm_std_ = 1.0f;
    AudioBinStatistics bin_statistics_;
    std::string characters_limit_, frames_limit_;  // what sets About()'s limits, for the messages
};

}  // namespace cyxwiz
