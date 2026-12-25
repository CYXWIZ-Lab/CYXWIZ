#pragma once

// The work of the window Compare Voices: loads a trained speaker model and
// compares two voices with it on a worker (model_window_session.h). A voice is
// one or more recordings of one person (voice_model.h: how they are put
// together and compared). A recording that was heard is not heard again, so a
// comparison of the same recordings in another order is there at once.

#include "model_window_session.h"
#include "voice_model.h"

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz {

// The recordings of the two voices.
struct TwoVoices {
    std::vector<std::filesystem::path> voice1, voice2;
    bool operator==(const TwoVoices&) const = default;
};

// `file` is in `files`, under this path or another one to the same file.
bool HoldsRecording(const std::vector<std::filesystem::path>& files, const std::filesystem::path& file);

// Why the two cannot be compared, by their files alone: a voice without a
// recording, or one recording in both. "" when they can.
std::string VoicesRefusal(const TwoVoices& voices);

struct ComparedVoices {
    TwoVoices voices;
    double score = 0.0;  // VoiceModel::Score
};

class CompareSession : public ModelSession<VoiceModel, ComparedVoices> {
public:
    explicit CompareSession(ModelProgress watch = {});
    // Compares them with the loaded model. "" when it started, else why not.
    // The last result stays until this one is there.
    std::string Compare(const TwoVoices& voices);
};

}  // namespace cyxwiz
