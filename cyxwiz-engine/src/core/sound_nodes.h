#pragma once

// Which nodes work on sounds. On the graph's node types alone: a screen or a
// small test that only asks this needs nothing of the sound code.

#include "graph_model.h"

namespace cyxwiz {

// A node that turns the clips into features: Spectrogram, Mel Spectrogram,
// MFCC, Kaldi Filterbank or Chroma.
inline bool IsAudioFeatureNode(::gui::NodeType type) {
    switch (type) {
        case ::gui::NodeType::Spectrogram:
        case ::gui::NodeType::MelSpectrogram:
        case ::gui::NodeType::MFCC:
        case ::gui::NodeType::KaldiFilterbank:
        case ::gui::NodeType::Chroma: return true;
        default: return false;
    }
}

// The nodes whose step is done once on every recording, whole, before anything
// else reads it (recording_steps.h).
inline bool IsRecordingStepNode(::gui::NodeType type) {
    return type == ::gui::NodeType::VoiceActivity || type == ::gui::NodeType::EvenLevel;
}

// Every node that changes sounds, or makes features of them, before a model
// reads them.
inline bool IsSoundStepNode(::gui::NodeType type) {
    return IsAudioFeatureNode(type) || IsRecordingStepNode(type) || type == ::gui::NodeType::AudioAugmentation;
}

}  // namespace cyxwiz
