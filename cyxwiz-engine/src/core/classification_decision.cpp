#include "classification_argmax.h"
#include "classification_decision.h"

#include "algorithms/arrayfire_backend_utils.h"
#include "metric_accumulator.h"
#include "metric_learning_mining.h"

#include <cyxwiz/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include <arrayfire.h>
#include "algorithms/arrayfire_host_values.h"

namespace cyxwiz {

namespace {

// predictions [3T, D]: rows 0..T-1 anchors, T..2T-1 positives, 2T..3T-1
// negatives (squared distances order the same as distances).
ClassificationDecisionScalar BuildTripletOrderScalar(
    const Tensor& predictions,
    size_t triplets) {
    const auto& shape = predictions.Shape();
    if (shape.size() != 2 || shape[0] % 3 != 0 || shape[0] / 3 != triplets ||
        predictions.GetDataType() != DataType::Float32) {
        return {};
    }
    try {
        const af::array all = predictions.GetArrayRowMajor2D();
        const double count = static_cast<double>(triplets);
        const af::array a = all(af::seq(0.0, count - 1.0), af::span);
        const af::array p = all(af::seq(count, 2.0 * count - 1.0), af::span);
        const af::array n = all(af::seq(2.0 * count, 3.0 * count - 1.0), af::span);
        const af::array d_ap = af::sum((a - p) * (a - p), 1);
        const af::array d_an = af::sum((a - n) * (a - n), 1);
        af::array correct = af::sum(af::flat((d_ap < d_an).as(f32)));
        af::array counts = af::join(
            0, correct, af::constant(static_cast<float>(triplets), 1));
        counts.eval();
        return {Tensor::FromSemanticArray(counts, {2})};
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("TripletDecisionCount", e));
    }
}

// predictions [2P, D]: rows 0..P-1 firsts, P..2P-1 seconds; similar [P] is 1
// for a same-class pair. A pair is called similar when its distance is below
// the threshold (PairDistance) or its cosine above it (PairCosine).
ClassificationDecisionScalar BuildPairDecisionScalar(
    const Tensor& predictions,
    const Tensor& similar,
    size_t pairs,
    ClassificationDecisionMode mode,
    float threshold) {
    const auto& shape = predictions.Shape();
    if (shape.size() != 2 || shape[0] % 2 != 0 || shape[0] / 2 != pairs || similar.NumElements() != pairs ||
        predictions.GetDataType() != DataType::Float32 || similar.GetDataType() != DataType::Float32) {
        return {};
    }
    const bool by_distance = mode == ClassificationDecisionMode::PairDistance;
    // As the backend Cosine Embedding loss.
    constexpr float kCosineEpsilon = 1.0e-12f;
    try {
        const af::array all = predictions.GetArrayRowMajor2D();
        const double count = static_cast<double>(pairs);
        const af::array a = all(af::seq(0.0, count - 1.0), af::span);
        const af::array b = all(af::seq(count, 2.0 * count - 1.0), af::span);
        const af::array called_similar = by_distance
            ? af::sqrt(af::sum((a - b) * (a - b), 1)) < threshold
            : af::sum(a * b, 1) / af::sqrt((af::sum(a * a, 1) + kCosineEpsilon) *
                                           (af::sum(b * b, 1) + kCosineEpsilon)) > threshold;
        const af::array truth = af::flat(similar.GetSemanticArray()) == 1.0f;
        af::array correct = af::sum(af::flat((af::flat(called_similar) == truth).as(f32)));
        af::array counts = af::join(0, correct, af::constant(static_cast<float>(pairs), 1));
        counts.eval();
        return {Tensor::FromSemanticArray(counts, {2})};
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PairDecisionCount", e));
    }
}

// predictions [N, D] and the batch's class ids: the triplets / pairs the loss
// mines, decided as in the stacked modes, on the device like the mining.
ClassificationDecisionScalar BuildMinedDecisionScalar(
    const Tensor& predictions,
    const Tensor& class_ids,
    ClassificationDecisionMode mode,
    float threshold) {
    const auto& shape = predictions.Shape();
    if (shape.size() != 2 || shape[0] == 0 || predictions.GetDataType() != DataType::Float32) {
        return {};
    }
    const bool cosine = mode == ClassificationDecisionMode::PairCosineHard;
    const Tensor ids = BatchClassIds(class_ids, shape[0]);
    const Tensor distances = MiningDistances(predictions, cosine ? MiningDistance::Cosine : MiningDistance::Euclidean);
    Tensor correct;
    size_t total = 0;
    if (mode == ClassificationDecisionMode::TripletOrderHard ||
        mode == ClassificationDecisionMode::TripletOrderSemiHard) {
        const MinedTriplets triplets = MineTriplets(
            ids, distances,
            mode == ClassificationDecisionMode::TripletOrderHard ? MetricMining::Hard : MetricMining::SemiHard);
        total = triplets.count;
        if (total > 0) {
            correct = DistancesAt(distances, triplets.anchors, triplets.positives) <
                      DistancesAt(distances, triplets.anchors, triplets.negatives);
        }
    } else {
        // Cosine distance is 1 - cos: cos > threshold is distance < 1 - threshold.
        const float cut = cosine ? 1.0f - threshold : threshold;
        const MinedPairs pairs = MinePairs(ids, distances);
        total = pairs.count;
        if (total > 0) {
            correct = (DistancesAt(distances, pairs.firsts, pairs.seconds) < cut) == (pairs.similar == 1.0f);
        }
    }
    try {
        const af::array hits = total > 0 ? af::sum(af::flat(correct.GetRowMajorFlatArray()).as(f32))
                                         : af::constant(0.0f, 1);
        af::array counts = af::join(0, hits, af::constant(static_cast<float>(total), 1));
        counts.eval();
        return {Tensor::FromSemanticArray(counts, {2})};
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MinedDecisionCount", e));
    }
}

// [batch, width] rows on the device from any layout with that element count.
af::array DecisionRows(const Tensor& values, size_t batch, size_t width, const char* what) {
    if (width > static_cast<size_t>((std::numeric_limits<int32_t>::max)()) ||
        batch > (std::numeric_limits<size_t>::max)() / width ||
        batch > static_cast<size_t>((std::numeric_limits<dim_t>::max)()) / width) {
        throw std::overflow_error("ClassificationDecisionCount: shape exceeds the class index or element limit");
    }
    if (values.NumElements() != batch * width) {
        throw std::invalid_argument(std::string("ClassificationDecisionCount: ") + what + " hold " +
                                    std::to_string(values.NumElements()) + " values, expected " +
                                    std::to_string(batch) + " x " + std::to_string(width));
    }
    // Already [batch, width] (a model's output): its rows as they are. A
    // Reshape to the same shape turned them into a flat copy and back, two
    // transposes on every batch.
    const auto& shape = values.Shape();
    if (shape.size() == 2 && shape[0] == batch && shape[1] == width) {
        return values.GetArrayRowMajor2D().as(f32);
    }
    return values.Reshape({batch, width}).GetArrayRowMajor2D().as(f32);
}

struct RowDecisions {
    af::array correct;
    std::optional<af::array> device_total;  // Empty when the total is known on the host.
    size_t host_total;
};

RowDecisions CountRows(
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode,
    std::optional<int> ignore_index) {
    const af::array pred = DecisionRows(predictions, batch_size, output_width, "predictions");
    const bool class_index_targets =
        (targets.GetDataType() == DataType::Int32 || targets.GetDataType() == DataType::Int64) &&
        targets.NumElements() == batch_size;
    af::array correct_mask;
    std::optional<af::array> device_total;
    size_t host_total = batch_size;
    // Keep the usual Float32 reduction within its exact integer range.
    const af::dtype count_type = batch_size <= (size_t{1} << 24) ? f32 : s64;
    if (mode == ClassificationDecisionMode::BinaryLogit ||
        mode == ClassificationDecisionMode::BinaryProbability) {
        // Column 0 decides, as the host helpers do.
        const float cut = mode == ClassificationDecisionMode::BinaryLogit ? 0.0f : 0.5f;
        const af::array target = class_index_targets
            ? af::flat(targets.GetRowMajorFlatArray()).as(f32)
            : DecisionRows(targets, batch_size, output_width, "targets").col(0);
        correct_mask = (pred.col(0) >= cut) == (target >= 0.5f);
    } else if (class_index_targets) {
        // Keep Int64 labels intact. Narrowing first can turn a different
        // class into the winner or into the ignored class.
        const af::array target_indices = af::flat(targets.GetRowMajorFlatArray());
        const auto winners = FirstArgmaxRows(pred).as(target_indices.type());
        correct_mask = winners == target_indices;
        if (ignore_index) {
            // Out-of-range sentinels cannot equal the predicted class.
            if (*ignore_index >= 0 && static_cast<size_t>(*ignore_index) < output_width)
                correct_mask = correct_mask && (target_indices != *ignore_index);
            // A small batcher's labels often remain current after upload.
            // Accuracy counts labels, even when the loss uses class weights.
            if (batch_size <= 4096 && targets.HasCurrentHostData()) {
                const auto count_valid = [&](const auto* ids) {
                    const auto ignored = std::count(ids, ids + batch_size, *ignore_index);
                    return batch_size - static_cast<size_t>(ignored);
                };
                host_total = targets.GetDataType() == DataType::Int32
                    ? count_valid(targets.ReadData<int32_t>()) : count_valid(targets.ReadData<int64_t>());
            } else {
                device_total = af::sum((target_indices != *ignore_index).as(count_type));
                host_total = 0;
            }
        }
    } else {
        const af::array target = DecisionRows(targets, batch_size, output_width, "targets");
        correct_mask = FirstArgmaxRows(pred) == FirstArgmaxRows(target);
    }
    return {af::sum(af::flat(correct_mask.as(count_type))), std::move(device_total), host_total};
}

} // namespace

ClassificationDecisionScalar BuildClassificationDecisionScalar(
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode,
    std::optional<int> ignore_index,
    float pair_threshold) {
    if (batch_size == 0 || output_width == 0) {
        return {};
    }
    if (mode == ClassificationDecisionMode::TripletOrder) {
        return BuildTripletOrderScalar(predictions, batch_size);
    }
    if (mode == ClassificationDecisionMode::PairDistance ||
        mode == ClassificationDecisionMode::PairCosine) {
        return BuildPairDecisionScalar(predictions, targets, batch_size, mode, pair_threshold);
    }
    if (IsMinedMetricDecision(mode)) {
        return BuildMinedDecisionScalar(predictions, targets, mode, pair_threshold);
    }

    try {
        const auto row = CountRows(predictions, targets, batch_size, output_width, mode, ignore_index);
        // The standalone API always returns a Float32 pair.
        const af::array valid = row.device_total
            ? row.device_total->as(f32) : af::constant(static_cast<float>(row.host_total), 1);
        af::array counts = af::join(0, row.correct.as(f32), valid);
        counts.eval();
        return {Tensor::FromSemanticArray(counts, {2})};
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("ClassificationDecisionCount", e));
    }
}

std::optional<size_t> MetricAccumulator::AddClassification(
    const Tensor& predictions, const Tensor& targets, size_t batch_size, size_t output_width,
    ClassificationDecisionMode mode, std::optional<int> ignore_index, float pair_threshold) {
    if (batch_size == 0 || output_width == 0) return std::nullopt;
    if (mode != ClassificationDecisionMode::MulticlassScores && mode != ClassificationDecisionMode::BinaryLogit &&
        mode != ClassificationDecisionMode::BinaryProbability) {
        AddCounts(BuildClassificationDecisionScalar(predictions, targets, batch_size, output_width, mode,
                                                    ignore_index, pair_threshold).counts.GetSemanticArray());
        return std::nullopt;
    }
    try {
        const auto row = CountRows(predictions, targets, batch_size, output_width, mode, ignore_index);
        if (!row.device_total) {
            AccumulateCounts(row.correct, row.host_total);
            if (mode == ClassificationDecisionMode::MulticlassScores && ignore_index &&
                (targets.GetDataType() == DataType::Int32 || targets.GetDataType() == DataType::Int64) &&
                targets.NumElements() == batch_size)
                return row.host_total;
        } else {
            AddCounts(af::join(0, row.correct, *row.device_total));
        }
        return std::nullopt;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("ClassificationDecisionCount", e));
    }
}

ClassificationDecisionCount ReadClassificationDecisionScalar(
    const ClassificationDecisionScalar& scalar,
    std::string_view operation) {
    if (scalar.counts.NumElements() != 2 ||
        scalar.counts.GetDataType() != DataType::Float32) {
        return {};
    }

    const ScopedArrayFireHostSyncAttribution sync_attribution(
        ArrayFireHostSyncCategory::MetricScalarReadback,
        std::string(operation));
    const float* counts = scalar.counts.ReadData<float>();
    const float correct = counts[0];
    const float total = counts[1];
    if (!std::isfinite(total) || total <= 0.0f) {
        return {};
    }
    if (total >= static_cast<float>((std::numeric_limits<size_t>::max)()))
        throw std::overflow_error("ClassificationDecisionCount: count exceeds size_t");
    const auto rounded_total = static_cast<size_t>(std::round(total));
    if (!std::isfinite(correct) || correct <= 0.0f) {
        return {0, rounded_total};
    }
    return {static_cast<size_t>(std::round(std::min(correct, total))), rounded_total};
}

ClassificationDecisionCount CountClassificationDecisionScalars(
    const Tensor& predictions,
    const Tensor& targets,
    size_t batch_size,
    size_t output_width,
    ClassificationDecisionMode mode,
    std::optional<int> ignore_index,
    float pair_threshold) {
    return ReadClassificationDecisionScalar(
        BuildClassificationDecisionScalar(
            predictions, targets, batch_size, output_width, mode,
            ignore_index, pair_threshold));
}

} // namespace cyxwiz
