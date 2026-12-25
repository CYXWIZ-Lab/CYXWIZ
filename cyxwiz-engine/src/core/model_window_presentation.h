#pragma once

// What every window that runs a trained model says alike (Speak, Clean a
// Recording): which model it is, that it was checked, why it waits, the job's
// stage, why its button is off, and what Save WAV did. Pure: no ImGui, no
// device, no model.

#include "model_window_session.h"

#include <cyxwiz/audio_processing.h>

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz::model_window {

// The model's name: its run's folder; a checkpoint folder of another name is
// its own name. `kind`: "best checkpoint, epoch 12", "" when the folder's
// name does not say.
struct ModelName {
    std::string name, kind;
};
ModelName NameOf(const std::filesystem::path& checkpoint);

struct Fact {
    std::string key, value;
};
// The loaded model in words, made once for each model.
struct Description {
    std::filesystem::path checkpoint;  // the folder it was read from
    std::string line;                  // "40 mel bins · hop 64 · 8000 Hz"
    std::vector<Fact> details;         // the Details block, without the folder
    std::vector<std::string> checks;   // what loading it checked
};
// "40 mel bins · hop 64 · 8000 Hz · loaded, 2 checks passed".
std::string LoadedLine(const Description& model);

// "tiny_tts loads when the device is free: Training is using the device."
// `device_busy`: ModelWindowSession::DeviceBusy's.
std::string WaitingLine(const std::filesystem::path& wanted, const std::string& device_busy);

// The running job: its stage in words and how far it is, 0 to 1.
struct Stage {
    std::string text;
    float fraction = 0.0f;
};
Stage StageOf(const ModelWindowSession::State& now);

// Why the window's button is off, "" when it can be pressed. `model`: "a speech
// model"; `input`: what is wrong with what the model is given, "" when nothing;
// `run`: the button's verb, "generate".
std::string RunBlocker(const ModelWindowSession::State& now, const std::string& model, const std::string& input,
                       const std::string& device_busy, const std::string& run);

// What Save WAV did: "Saved speech.wav", or why there is no file.
std::string SavedText(const AudioWriteResult& written, const std::filesystem::path& file);

}  // namespace cyxwiz::model_window
