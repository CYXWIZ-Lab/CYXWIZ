#pragma once

// A trained speaker model that turns recordings into voices: each recording in,
// its embedding out, from the checkpoint folder alone (the graph, the fitted
// steps and the weights stored there; no dataset and no canvas). A recording is
// prepared by the training's own code (audio_manifest.h, prepared_audio_reader.h),
// and the model runs up to the layer its side nodes read (ForwardEmbeddings).
//
// Two voices are compared as the model's Test compared its pairs: by the cosine
// between their embeddings, or by the distance between them (Pair Metrics'
// Compare by). The voice of several recordings is the mean of their embeddings,
// where the Test looked at directions only each brought to length 1 first, so
// no recording counts more than another. The threshold that says whether two
// voices are one person is the one of the checkpoint's kept Test
// (pair_scores.h).
//
// Errors are std::runtime_error with what to change.

#include "audio_clip_mode.h"
#include "fitted_step.h"
#include "graph_compiler.h"
#include "loaded_model.h"
#include "pair_scores.h"
#include "role_transform.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cyxwiz {

class IExecutableModel;

class VoiceModel {
public:
    // What the checkpoint says about itself.
    struct Facts {
        std::filesystem::path checkpoint;  // the folder read (a run's best, when a run was given)
        std::string embedding_layer;       // the layer that gives the embedding
        size_t numbers = 0;                // in an embedding; 0: the graph does not say
        bool cosine = true;                // how voices are compared; false: by the distance
        // Test held people who are not in Train (whole classes apart), so the
        // scores are about people it never heard.
        bool tested_on_others = false;
        int sample_rate = 0;               // the recordings are read at it
        AudioClipMode clip_mode = AudioClipMode::Head;
        double clip_seconds = 0.0;         // the length cap; 0: each recording whole
        // The whole Test this checkpoint was given: its equal error rate, the
        // threshold and the scores of the Test pairs. Unset: none was kept,
        // and `no_scores` says why, with the way out.
        std::optional<PairScores> scores;
        std::string no_scores;
    };

    // Reads a checkpoint folder, or a run's best checkpoint, on the selected
    // device. Refused by name: a model that reads no recordings, whose graph
    // names no layer to compare, or that was made by another version of the
    // audio features.
    static std::unique_ptr<VoiceModel> Load(const std::filesystem::path& checkpoint, const ModelCancel& cancel = {},
                                            const ModelProgress& progress = {});
    ~VoiceModel();
    VoiceModel(const VoiceModel&) = delete;
    VoiceModel& operator=(const VoiceModel&) = delete;

    const Facts& About() const { return facts_; }

    // The embedding of each recording, in the order given, as the layer gives
    // it (no scaling). Any rate and any file type the Engine reads. Refused by
    // its name: a recording that training could not use, a silent one and one
    // too short for the model. Empty when stopped. A recording that was heard
    // before and has not changed since is not heard again. One call at a time.
    std::vector<std::vector<float>> Embed(const std::vector<std::filesystem::path>& recordings,
                                          const ModelCancel& cancel = {}, const ModelProgress& progress = {});

    // How alike two voices are, each of one or more recordings' embeddings: the
    // cosine between them (the higher, the more alike), or their distance (the
    // lower).
    double Score(const std::vector<std::vector<float>>& voice1, const std::vector<std::vector<float>>& voice2) const;

private:
    // A file as it was when it was heard.
    using HeardKey = std::tuple<std::filesystem::path, uint64_t, int64_t>;

    VoiceModel();
    // Hears `recordings` into heard_ under `keys`. False: stopped.
    bool Hear(const std::vector<std::filesystem::path>& recordings, const std::vector<HeardKey>& keys,
              const ModelCancel& cancel, const ModelProgress& progress);
    std::vector<float> VoiceOf(const std::vector<std::vector<float>>& embeddings) const;

    Facts facts_;
    ModelDevice device_;
    TrainingConfiguration config_;
    std::unique_ptr<IExecutableModel> model_;
    int64_t clip_samples_ = 0;
    std::optional<RoleTransform> normalize_;
    std::vector<FittedStep> fitted_steps_;
    bool unit_length_ = true;  // the Test brought each embedding to length 1
    std::map<HeardKey, std::vector<float>> heard_;
};

}  // namespace cyxwiz
