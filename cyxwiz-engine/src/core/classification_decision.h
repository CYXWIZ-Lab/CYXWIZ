#pragma once

#include "graph_model.h"
#include "loss_prediction_form.h"
#include "metric_learning_batch.h"

#include <cyxwiz/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace cyxwiz {

enum class ClassificationDecisionMode {
    MulticlassScores,
    BinaryProbability,
    BinaryLogit,
    // Triplet Loss over stacked [anchors; positives; negatives] embeddings:
    // a triplet is correct when d(anchor, positive) < d(anchor, negative).
    TripletOrder,
    // Pair losses over stacked [firsts; seconds] embeddings and 1/0 similar
    // labels: a pair is called similar when its distance is below
    // (Contrastive) or its cosine above (Cosine Embedding) the pair threshold.
    PairDistance,
    PairCosine,
    // The same decisions over the triplets / pairs the loss mines from an
    // unstacked [N, D] batch with its class ids (metric_learning_mining.h).
    TripletOrderHard,
    TripletOrderSemiHard,
    PairDistanceHard,
    PairCosineHard,
};

inline bool IsMinedMetricDecision(ClassificationDecisionMode mode) {
    return mode == ClassificationDecisionMode::TripletOrderHard ||
           mode == ClassificationDecisionMode::TripletOrderSemiHard ||
           mode == ClassificationDecisionMode::PairDistanceHard ||
           mode == ClassificationDecisionMode::PairCosineHard;
}

inline bool UsesScalarBinaryTargets(gui::NodeType loss_type) {
    return loss_type == gui::NodeType::BCELoss ||
           loss_type == gui::NodeType::BCEWithLogits;
}

// The losses that read one class number per row (PyTorch's class-index
// targets): Cross Entropy, NLL, Focal, Angular Margin Loss and the Preference
// Loss (one token id per position). Their runs train on int class indices whatever the graph
// holds (role_transform.h, owner Q15).
inline bool UsesClassIndexTargets(gui::NodeType loss_type) {
    return loss_type == gui::NodeType::CrossEntropyLoss || loss_type == gui::NodeType::NLLLoss ||
           loss_type == gui::NodeType::FocalLoss || loss_type == gui::NodeType::PreferencePairLoss ||
           loss_type == gui::NodeType::AngularMarginLoss;
}

// mining: the Pair / Triplet Dataset Builder's (config.metric_mining).
inline ClassificationDecisionMode ClassificationDecisionModeForLoss(
    gui::NodeType loss_type,
    MetricMining mining = MetricMining::Random) {
    const bool random = mining == MetricMining::Random;
    if (loss_type == gui::NodeType::TripletLoss) {
        if (random) return ClassificationDecisionMode::TripletOrder;
        return mining == MetricMining::Hard ? ClassificationDecisionMode::TripletOrderHard
                                            : ClassificationDecisionMode::TripletOrderSemiHard;
    }
    if (loss_type == gui::NodeType::ContrastiveLoss) {
        return random ? ClassificationDecisionMode::PairDistance : ClassificationDecisionMode::PairDistanceHard;
    }
    if (loss_type == gui::NodeType::CosineEmbeddingLoss) {
        return random ? ClassificationDecisionMode::PairCosine : ClassificationDecisionMode::PairCosineHard;
    }
    if (loss_type == gui::NodeType::BCEWithLogits) {
        return ClassificationDecisionMode::BinaryLogit;
    }
    if (loss_type == gui::NodeType::BCELoss) {
        return ClassificationDecisionMode::BinaryProbability;
    }
    return ClassificationDecisionMode::MulticlassScores;
}

inline int ClassificationPredictedClass(
    const float* scores,
    size_t width,
    ClassificationDecisionMode mode) {
    if (!scores || width == 0) return 0;
    if (mode == ClassificationDecisionMode::BinaryLogit) {
        return scores[0] >= 0.0f ? 1 : 0;
    }
    if (mode == ClassificationDecisionMode::BinaryProbability) {
        return scores[0] >= 0.5f ? 1 : 0;
    }
    return static_cast<int>(std::distance(
        scores, std::max_element(scores, scores + width)));
}

inline int ClassificationTargetClass(
    const float* targets,
    size_t width,
    ClassificationDecisionMode mode) {
    if (!targets || width == 0) return 0;
    if (mode != ClassificationDecisionMode::MulticlassScores) {
        return targets[0] >= 0.5f ? 1 : 0;
    }
    return static_cast<int>(std::distance(
        targets, std::max_element(targets, targets + width)));
}

struct ClassificationDecisionCount {
    size_t correct = 0;
    size_t total = 0;
};

struct ClassificationDecisionScalar {
    // Float32 [2] kept device-resident as {correct, valid_target_count}.
    Tensor counts;
};

inline ClassificationDecisionCount CountClassificationDecisions(
    const float* predictions,
    const float* targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode) {
    ClassificationDecisionCount result;
    if (!predictions || !targets || output_width == 0) return result;

    for (size_t row = 0; row < batch_size; ++row) {
        const float* prediction = predictions + row * output_width;
        const float* target = targets + row * output_width;
        if (ClassificationPredictedClass(prediction, output_width, mode) ==
            ClassificationTargetClass(target, output_width, mode)) {
            ++result.correct;
        }
        ++result.total;
    }
    return result;
}

ClassificationDecisionCount CountClassificationDecisionScalars(
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode,
    std::optional<int> ignore_index = std::nullopt,
    float pair_threshold = 0.0f);

ClassificationDecisionScalar BuildClassificationDecisionScalar(
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode,
    std::optional<int> ignore_index = std::nullopt,
    float pair_threshold = 0.0f);

ClassificationDecisionCount ReadClassificationDecisionScalar(
    const ClassificationDecisionScalar& scalar,
    std::string_view operation = "ClassificationDecision::CorrectCount");

inline float ClassificationAccuracy(
    const float* predictions,
    const float* targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode) {
    const auto count = CountClassificationDecisions(
        predictions, targets, batch_size, output_width, mode);
    return count.total > 0
        ? static_cast<float>(count.correct) / static_cast<float>(count.total)
        : 0.0f;
}

inline float ClassificationConfidence(
    const float* scores,
    size_t width,
    int predicted_class,
    ClassificationDecisionMode mode) {
    if (!scores || width == 0) return 0.0f;
    if (mode == ClassificationDecisionMode::BinaryLogit) {
        const float logit = scores[0];
        const float positive = logit >= 0.0f
            ? 1.0f / (1.0f + std::exp(-logit))
            : std::exp(logit) / (1.0f + std::exp(logit));
        return predicted_class == 1 ? positive : 1.0f - positive;
    }
    if (mode == ClassificationDecisionMode::BinaryProbability) {
        const float positive = std::clamp(scores[0], 0.0f, 1.0f);
        return predicted_class == 1 ? positive : 1.0f - positive;
    }
    if (predicted_class < 0 ||
        static_cast<size_t>(predicted_class) >= width) {
        return 0.0f;
    }

    const float max_score = *std::max_element(scores, scores + width);
    float exp_sum = 0.0f;
    for (size_t i = 0; i < width; ++i) {
        exp_sum += std::exp(scores[i] - max_score);
    }
    return exp_sum > 0.0f
        ? std::exp(scores[predicted_class] - max_score) / exp_sum
        : 0.0f;
}

// Append one row. Only callers without a known head (legacy model packages)
// may infer the form from the values. Logits can also sum to one.
inline size_t ClassificationClassProbabilities(
    const float* scores,
    size_t width,
    ClassificationDecisionMode mode,
    std::vector<float>& out,
    PredictionForm form = PredictionForm::Unknown) {
    if (!scores || width == 0) return 0;
    if (mode == ClassificationDecisionMode::BinaryLogit ||
        mode == ClassificationDecisionMode::BinaryProbability) {
        const float positive = ClassificationConfidence(scores, width, 1, mode);
        out.push_back(1.0f - positive);
        out.push_back(positive);
        return 2;
    }
    if (form == PredictionForm::Unknown) {
        float sum = 0.0f;
        bool distribution = true;
        for (size_t i = 0; i < width; ++i) {
            distribution = distribution && scores[i] >= 0.0f && scores[i] <= 1.0f;
            sum += scores[i];
        }
        if (distribution && std::abs(sum - 1.0f) <= 1e-3f) form = PredictionForm::Softmax;
    }
    if (form == PredictionForm::Softmax || form == PredictionForm::Probability) {
        out.insert(out.end(), scores, scores + width);
    } else if (form == PredictionForm::LogSoftmax) {
        for (size_t i = 0; i < width; ++i) out.push_back(std::exp(scores[i]));
    } else {
        const float top = *std::max_element(scores, scores + width);
        const size_t first = out.size();
        double sum = 0.0;
        for (size_t i = 0; i < width; ++i) {
            const float weight = std::exp(scores[i] - top);
            out.push_back(weight);
            sum += weight;
        }
        for (size_t i = first; i < out.size(); ++i) out[i] = static_cast<float>(out[i] / sum);
    }
    return width;
}

} // namespace cyxwiz
