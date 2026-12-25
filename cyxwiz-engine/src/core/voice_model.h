#pragma once

// A trained speaker model that turns recordings into voices: each recording in,
// its embedding out, from the checkpoint folder alone (the graph, the fitted
// steps and the weights stored there; no dataset and no canvas). A recording is
// prepared by the training's own code (audio_manifest.h, prepared_audio_reader.h),
// and the model runs up to the layer its side nodes read (ForwardEmbeddings).
// The threshold that says whether two voices are one person is the one of the
// checkpoint's kept Test (pair_scores.h).
//
// Errors are std::runtime_error with what to change.

#include "audio_clip_mode.h"
#include "fitted_step.h"
#include "graph_compiler.h"
#include "pair_scores.h"
#include "role_transform.h"

#include <cyxwiz/device.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class IExecutableModel;

// True: stop. Asked between the stages and before each batch of recordings.
using VoiceCancel = std::function<bool()>;

class VoiceModel {
public:
    // What the checkpoint says about itself.
    struct Facts {
        std::filesystem::path checkpoint;  // the folder read (a run's best, when a run was given)
        std::string embedding_layer;       // the layer that gives the embedding
        int sample_rate = 0;               // the recordings are read at it
        AudioClipMode clip_mode = AudioClipMode::Head;
        double clip_seconds = 0.0;         // the length cap; 0: each recording whole
        // The whole Test this checkpoint was given: its equal error rate, the
        // threshold and the scores of the Test pairs. Unset: none was kept,
        // and `no_scores` says so.
        std::optional<PairScores> scores;
        std::string no_scores;
    };

    // Reads a checkpoint folder, or a run's best checkpoint, on the selected
    // device. Refused by name: a model that reads no recordings, whose graph
    // names no layer to compare, or that was made by another version of the
    // audio features.
    static std::unique_ptr<VoiceModel> Load(const std::filesystem::path& checkpoint, const VoiceCancel& cancel = {});
    ~VoiceModel();
    VoiceModel(const VoiceModel&) = delete;
    VoiceModel& operator=(const VoiceModel&) = delete;

    const Facts& About() const { return facts_; }

    // The embedding of each recording, in the order given, as the layer gives
    // it (no scaling). Any rate and any file type the Engine reads. A recording
    // that training could not use is refused by its name. Empty when stopped.
    std::vector<std::vector<float>> Embed(const std::vector<std::filesystem::path>& recordings,
                                          const VoiceCancel& cancel = {});

private:
    VoiceModel();
    void ActivateDevice() const;

    Facts facts_;
    ProcessDeviceSelection device_;
    TrainingConfiguration config_;
    std::unique_ptr<IExecutableModel> model_;
    int64_t clip_samples_ = 0;
    std::optional<RoleTransform> normalize_;
    std::vector<FittedStep> fitted_steps_;
};

}  // namespace cyxwiz
