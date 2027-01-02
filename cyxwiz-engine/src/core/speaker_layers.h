#pragma once

// The settings of the speaker recognition graph's nodes (TOFIX251 251.21e):
// Attentive Pool, Cosine Dense, Angular Margin Loss, and the choices Data Split
// and Pair Metrics got for it. Read from a node's parameters here once, for the
// compiler, the model builder, the training run, Properties and the code
// export. Header-only, no Tensor, no backend dependency.

#include "graph_model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace cyxwiz {

using SpeakerLayerParams = std::map<std::string, std::string>;

namespace speaker_layer_detail {

inline std::string Text(const SpeakerLayerParams& params, const char* key, const char* fallback) {
    const auto it = params.find(key);
    return it == params.end() || it->second.empty() ? std::string(fallback) : it->second;
}

// A whole number from `lowest` up; throws std::invalid_argument with `what`.
inline int Whole(const SpeakerLayerParams& params, const char* key, const char* fallback, int lowest,
                 const std::string& what) {
    const std::string text = Text(params, key, fallback);
    try {
        size_t used = 0;
        const int value = std::stoi(text, &used);
        if (used == text.size() && value >= lowest) return value;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument(what + " must be a whole number from " + std::to_string(lowest) + ", not '" + text +
                                "'");
}

inline float Number(const SpeakerLayerParams& params, const char* key, const char* fallback, const std::string& what) {
    const std::string text = Text(params, key, fallback);
    try {
        size_t used = 0;
        const float value = std::stof(text, &used);
        if (used == text.size() && std::isfinite(value)) return value;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument(what + " must be a number, not '" + text + "'");
}

}  // namespace speaker_layer_detail

// Attentive Pool: the width of the layer that weighs the steps, and whether a
// step is weighed against the row's plain mean and std too.
struct AttentivePoolSettings {
    size_t attention_size = 128;
    bool context = true;
};

inline constexpr const char* kAttentionSizeParameter = "attention_size";
inline constexpr const char* kAttentionContextParameter = "context";

// Throws std::invalid_argument naming the setting.
inline AttentivePoolSettings ResolveAttentivePool(const SpeakerLayerParams& params) {
    AttentivePoolSettings settings;
    settings.attention_size = static_cast<size_t>(
        speaker_layer_detail::Whole(params, kAttentionSizeParameter, "128", 1, "Attention size"));
    const std::string context = speaker_layer_detail::Text(params, kAttentionContextParameter, "true");
    if (context != "true" && context != "false" && context != "1" && context != "0")
        throw std::invalid_argument("Know the whole clip must be on or off, not '" + context + "'");
    settings.context = context == "true" || context == "1";
    return settings;
}

// Cosine Dense: one output per Train class (counted from the data when the
// graph compiles), or a typed number; the scale its output is multiplied by,
// which an Angular Margin Loss after it reads too.
struct CosineDenseSettings {
    bool counted = true;
    size_t classes = 0;  // typed; 0 when counted
    float scale = 30.0f;
};

inline constexpr const char* kCosineClassesParameter = "classes";  // "train" or "typed"
inline constexpr const char* kCosineClassesTyped = "typed";
inline constexpr const char* kCosineClassCountParameter = "num_classes";
inline constexpr const char* kCosineScaleParameter = "scale";

// Throws std::invalid_argument naming the setting.
inline CosineDenseSettings ResolveCosineDense(const SpeakerLayerParams& params) {
    CosineDenseSettings settings;
    const std::string classes = speaker_layer_detail::Text(params, kCosineClassesParameter, "train");
    if (classes != "train" && classes != kCosineClassesTyped)
        throw std::invalid_argument("Classes must be train or typed, not '" + classes + "'");
    settings.counted = classes == "train";
    if (!settings.counted)
        settings.classes = static_cast<size_t>(
            speaker_layer_detail::Whole(params, kCosineClassCountParameter, "2", 2, "Number of classes"));
    settings.scale = speaker_layer_detail::Number(params, kCosineScaleParameter, "30", "Scale");
    if (!(settings.scale > 0.0f)) throw std::invalid_argument("Scale must be above 0");
    return settings;
}

// Angular Margin Loss: the angle the right class has to win by (radians), and
// the epoch the margin has grown to it by.
struct AngularMarginSettings {
    float margin = 0.2f;
    int grow_epochs = 10;
};

inline constexpr const char* kMarginParameter = "margin";
inline constexpr const char* kMarginGrowParameter = "grow_epochs";
// Written by the compiler from the Cosine Dense before the loss: the loss has
// no scale of its own to set.
inline constexpr const char* kMarginScaleParameter = "scale";

// Throws std::invalid_argument naming the setting.
inline AngularMarginSettings ResolveAngularMargin(const SpeakerLayerParams& params) {
    AngularMarginSettings settings;
    settings.margin = speaker_layer_detail::Number(params, kMarginParameter, "0.2", "Margin");
    // Past pi / 2 the angle has no room left to win by.
    if (settings.margin < 0.0f || settings.margin >= 1.5707f)
        throw std::invalid_argument("Margin must be from 0 up to 1.57 (90 degrees)");
    settings.grow_epochs =
        speaker_layer_detail::Whole(params, kMarginGrowParameter, "10", 0, "Grow over (epochs)");
    return settings;
}

// The margin of training epoch `epoch` (from 1): 0 in the first, then straight
// up, whole from epoch grow_epochs on. 0 or 1 epochs: whole from the start. A
// resumed run asks with its own epoch, so it goes on where it was.
inline float AngularMarginInEpoch(const AngularMarginSettings& settings, int epoch) {
    if (settings.grow_epochs <= 1 || epoch >= settings.grow_epochs) return settings.margin;
    return settings.margin * static_cast<float>(std::max(epoch - 1, 0)) / static_cast<float>(settings.grow_epochs - 1);
}

// Data Split: what a part is made of. Rows (the default): every class is in
// every part. Whole classes: a class is in one part only.
inline constexpr const char* kSplitPartsOfParameter = "parts_of";
// The Data Split's Keep together: the column whose rows stay in one part.
inline constexpr const char* kSplitGroupColumnParameter = "group_column";
inline constexpr const char* kSplitPartsOfRows = "rows";
inline constexpr const char* kSplitPartsOfClasses = "classes";

inline bool SplitsWholeClasses(const SpeakerLayerParams& params) {
    return speaker_layer_detail::Text(params, kSplitPartsOfParameter, kSplitPartsOfRows) == kSplitPartsOfClasses;
}

// Pair Metrics: which rows are compared, and by what. A graph saved before the
// choices has neither parameter: pairs within each batch, by distance.
inline constexpr const char* kPairsParameter = "pairs";
inline constexpr const char* kPairsWithinBatch = "batch";
inline constexpr const char* kPairsAll = "all";
inline constexpr const char* kCompareParameter = "compare_by";
inline constexpr const char* kCompareDistance = "distance";
inline constexpr const char* kCompareCosine = "cosine";

inline bool ComparesEveryPair(const SpeakerLayerParams& params) {
    return speaker_layer_detail::Text(params, kPairsParameter, kPairsWithinBatch) == kPairsAll;
}
inline bool ComparesByCosine(const SpeakerLayerParams& params) {
    return speaker_layer_detail::Text(params, kCompareParameter, kCompareDistance) == kCompareCosine;
}

}  // namespace cyxwiz
