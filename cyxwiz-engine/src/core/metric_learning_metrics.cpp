#include "metric_learning_metrics.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_host_values.h"
#include "cyxwiz/layers/linear.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "algorithms/arrayfire_matmul.h"

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {

size_t FlattenedEmbeddingDim(const Tensor& embeddings) {
    const auto& shape = embeddings.Shape();
    if (shape.size() < 2 || shape[0] == 0) {
        throw std::invalid_argument(
            "metric-learning embeddings must be [batch, ...features]");
    }
    const size_t dim = embeddings.NumElements() / shape[0];
    if (dim == 0) {
        throw std::invalid_argument(
            "metric-learning embeddings must have non-empty features");
    }
    return dim;
}

int64_t ClassIdAt(const Tensor& class_ids, size_t row) {
    switch (class_ids.GetDataType()) {
    case DataType::Int64:
        return class_ids.ReadData<int64_t>()[row];
    case DataType::Int32:
        return static_cast<int64_t>(class_ids.ReadData<int32_t>()[row]);
    case DataType::Float32: {
        const float value = class_ids.ReadData<float>()[row];
        constexpr float kLargestExactFloatInteger = 16777216.0f;
        if (!std::isfinite(value) || std::trunc(value) != value ||
            std::fabs(value) > kLargestExactFloatInteger) {
            throw std::invalid_argument(
                "Float32 retrieval class IDs must be exact finite integers");
        }
        return static_cast<int64_t>(value);
    }
    default:
        throw std::invalid_argument(
            "retrieval class IDs must be Int64, Int32, or Float32");
    }
}

namespace {

constexpr const char* kPairMetricOperation = "MetricLearning::PairDistance";
constexpr const char* kRetrievalMetricOperation = "MetricLearning::Retrieval";
constexpr const char* kRowSearchOperation = "MetricLearning::RowSearch";
constexpr const char* kPairVerificationOperation = "MetricLearning::PairVerification";

// Counts are read back as float32, exact up to here.
constexpr size_t kMostSearchRows = size_t{1} << 24;

// Verification: with more rows than this the products of two pair counts below
// would not fit 64 bits.
constexpr size_t kMostVerificationRows = 32768;
constexpr size_t kMostScoreBins = 4096;
constexpr size_t kVerificationBlockValues = size_t{4} << 20;
// (1 - P_target) / P_target for P_target 0.01: a false accept's cost against a miss's.
constexpr long long kFalseAcceptWeight = 99;

struct EmbeddingShape {
    size_t batch = 0;
    size_t dim = 0;
};

EmbeddingShape ValidatePairInputs(const Tensor& embedding_a,
                                  const Tensor& embedding_b,
                                  const Tensor& pair_label,
                                  MetricLearningLabelConvention convention,
                                  double threshold) {
    if (embedding_a.GetDataType() != DataType::Float32 ||
        embedding_b.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("pair metric embeddings must be Float32");
    }
    if (embedding_a.Shape() != embedding_b.Shape()) {
        throw std::invalid_argument(
            "pair metric embeddings must have identical shapes");
    }
    const auto& shape = embedding_a.Shape();
    const size_t batch = shape.empty() ? 0 : shape[0];
    if (batch == 0) {
        throw std::invalid_argument("pair metric embeddings cannot be empty");
    }
    if (pair_label.GetDataType() != DataType::Float32 ||
        !TensorIsBatchVector(pair_label, batch)) {
        throw std::invalid_argument(
            "pair metric labels must be Float32 [batch] or [batch, 1]");
    }
    if (convention == MetricLearningLabelConvention::TripletNoLabels) {
        throw std::invalid_argument(
            "triplet label convention cannot score pair metrics");
    }
    if (!std::isfinite(threshold)) {
        throw std::invalid_argument("pair metric threshold must be finite");
    }
    return {batch, FlattenedEmbeddingDim(embedding_a)};
}

EmbeddingShape ValidateRetrievalInputs(const Tensor& embeddings,
                                       const Tensor& class_ids, size_t k) {
    if (embeddings.GetDataType() != DataType::Float32) {
        throw std::invalid_argument(
            "retrieval metric embeddings must be Float32");
    }
    const auto& shape = embeddings.Shape();
    const size_t batch = shape.empty() ? 0 : shape[0];
    if (batch < 2) {
        throw std::invalid_argument(
            "retrieval metrics require at least two embeddings");
    }
    if (k == 0) {
        throw std::invalid_argument("retrieval k must be non-zero");
    }
    if (batch > kMostSearchRows) {
        throw std::invalid_argument("retrieval metrics take at most " +
                                    std::to_string(kMostSearchRows) + " embeddings");
    }
    if (!TensorIsBatchVector(class_ids, batch)) {
        throw std::invalid_argument(
            "retrieval class IDs must be [batch] or [batch, 1]");
    }
    if (class_ids.GetDataType() != DataType::Int64 &&
        class_ids.GetDataType() != DataType::Int32 &&
        class_ids.GetDataType() != DataType::Float32) {
        throw std::invalid_argument(
            "retrieval class IDs must be Int64, Int32, or Float32");
    }
    return {batch, FlattenedEmbeddingDim(embeddings)};
}

// [batch, dim] on the device for embeddings of any rank (Reshape stays on the
// device).
af::array EmbeddingMatrix(const Tensor& embeddings, EmbeddingShape shape) {
    return embeddings.Reshape({shape.batch, shape.dim}).GetSemanticArray().as(f32);
}

template <typename Fn>
auto OnDevice(const char* operation, Fn&& fn) {
    try {
        return fn();
    } catch (const af::exception& error) {
        throw std::runtime_error(DeviceError(operation, error));
    }
}

void ValidatePairLabels(const af::array& labels,
                        MetricLearningLabelConvention convention) {
    const af::array valid = convention ==
                                    MetricLearningLabelConvention::
                                        ContrastiveZeroSimilarOneDissimilar
                                ? (labels == 0.0f) + (labels == 1.0f)
                                : (labels == 1.0f) + (labels == -1.0f);
    const af::array invalid_count = af::sum((valid == 0).as(u32));
    uint32_t invalid = 0;
    MaterializeArrayFireToHost(
        invalid_count, &invalid,
        ArrayFireHostSyncCategory::MetricInputValidation,
        "MetricLearning::PairDistance::LabelValidation", "arrayfire_scalar",
        "bounded_validation_readback", "valid label convention count");
    if (invalid != 0) {
        throw std::invalid_argument(
            "metric-learning pair label does not match convention");
    }
}

// How many values of a mask are true, one scalar read back.
uint32_t CountInvalid(const af::array& invalid, const char* operation, const char* what) {
    uint32_t count = 0;
    MaterializeArrayFireToHost(af::sum(af::flat(invalid).as(u32)), &count, ArrayFireHostSyncCategory::MetricInputValidation,
                               operation, "arrayfire_scalar", "bounded_validation_readback", what);
    return count;
}

// `words` and `operation` name the caller: "retrieval class IDs".
void ValidateExactClassIds(const Tensor& class_ids, const char* words, const char* operation) {
    if (class_ids.GetDataType() != DataType::Float32) {
        return;
    }
    constexpr float kLargestExactFloatInteger = 16777216.0f;
    const af::array values = af::flat(class_ids.GetSemanticArray()).as(f32);
    const af::array invalid = af::isNaN(values) || af::isInf(values) ||
                              values != af::trunc(values) ||
                              af::abs(values) > kLargestExactFloatInteger;
    if (CountInvalid(invalid, operation, "exact finite class ID count") != 0) {
        throw std::invalid_argument(
            std::string("Float32 ") + words + " must be exact finite integers");
    }
}

PairMetricResult ComputePairArrayFire(const Tensor& embedding_a,
                                      const Tensor& embedding_b,
                                      const Tensor& pair_label,
                                      MetricLearningLabelConvention convention,
                                      double threshold, EmbeddingShape shape) {
    const af::array left = EmbeddingMatrix(embedding_a, shape);
    const af::array right = EmbeddingMatrix(embedding_b, shape);
    const af::array labels = af::flat(pair_label.GetSemanticArray()).as(f32);
    ValidatePairLabels(labels, convention);

    const af::array difference = left - right;
    const af::array distances = af::sqrt(af::sum(difference * difference, 1));
    const af::array similar = convention ==
                                      MetricLearningLabelConvention::
                                          ContrastiveZeroSimilarOneDissimilar
                                  ? labels == 0.0f
                                  : labels == 1.0f;
    const af::array similar_f32 = similar.as(f32);
    const af::array dissimilar_f32 = 1.0f - similar_f32;
    const af::array predicted_similar =
        distances <= static_cast<float>(threshold);
    af::array aggregates = af::join(
        0, af::sum((predicted_similar == similar).as(f32)),
        af::sum(distances * similar_f32), af::sum(distances * dissimilar_f32));
    aggregates =
        af::join(0, aggregates, af::sum(similar_f32), af::sum(dissimilar_f32));
    aggregates.eval();

    float values[5] = {};
    MaterializeArrayFireToHost(
        aggregates, values, ArrayFireHostSyncCategory::MetricScalarReadback,
        kPairMetricOperation, "arrayfire_aggregate_vector",
        "bounded_metric_readback",
        "correct,positive_sum,negative_sum,positive_count,negative_count");

    PairMetricResult result;
    result.pair_count = shape.batch;
    result.threshold = threshold;
    result.positive_count = static_cast<size_t>(std::llround(values[3]));
    result.negative_count = static_cast<size_t>(std::llround(values[4]));
    result.accuracy =
        static_cast<double>(values[0]) / static_cast<double>(shape.batch);
    result.positive_distance_mean =
        result.positive_count == 0
            ? 0.0
            : static_cast<double>(values[1]) /
                  static_cast<double>(result.positive_count);
    result.negative_distance_mean =
        result.negative_count == 0
            ? 0.0
            : static_cast<double>(values[2]) /
                  static_cast<double>(result.negative_count);
    return result;
}

// Where the best right answer of each row ranks (RowSearchResult), [rows] f32; 0
// for a row without one. `rows` and `candidates` [n, D] and [m, D] f32, the item
// numbers [n] and [m] of one type.
af::array BestRanks(const af::array& rows, const af::array& candidates, const af::array& row_items,
                    const af::array& candidate_items, const RowSearchSettings& settings) {
    const dim_t n = rows.dims(0), m = candidates.dims(0);
    const unsigned width = static_cast<unsigned>(m);
    const bool distance = settings.score == SearchScore::Distance;
    constexpr double kNoScore = -std::numeric_limits<double>::infinity();
    const af::array numbers = af::range(af::dim4(1, m), 1, u32);
    const af::array items_across = af::transpose(candidate_items);
    af::array row_squares, squares_across;
    if (distance) {
        row_squares = af::sum(rows * rows, 1);
        squares_across = af::transpose(af::sum(candidates * candidates, 1));
    }
    af::array ranks = af::constant(0.0f, n, f32);
    const dim_t block = std::max<dim_t>(1, static_cast<dim_t>(settings.block_scores) / m);
    for (dim_t first = 0; first < n; first += block) {
        const dim_t end = std::min(first + block, n);
        const unsigned height = static_cast<unsigned>(end - first);
        const af::seq own(static_cast<double>(first), static_cast<double>(end - 1));
        af::array own_rows = rows;
        if (end - first < n) own_rows = rows(own, af::span);
        af::array score = DeviceMatMulNT(own_rows, candidates);
        if (distance) {
            const af::array squared =
                af::tile(row_squares(own), 1, width) + af::tile(squares_across, height) - 2.0f * score;
            // Rounding can put it just below 0. Selected, not bounded: a bound
            // makes a number of a NaN on some devices.
            score = -af::select(squared < 0.0f, 0.0, squared);
        }
        score.eval();
        const af::array number = af::tile(numbers, height);
        af::array counted = !af::isNaN(score);
        if (settings.leave_out_self) {
            const af::array self = af::range(af::dim4(height), 0, u32) + static_cast<unsigned>(first);
            counted = counted && number != af::tile(self, 1, width);
        }
        const af::array right =
            counted && af::tile(row_items(own), 1, width) == af::tile(items_across, height);
        const af::array best = af::tile(af::max(af::select(right, score, kNoScore), 1), 1, width);
        // The lowest candidate number among the right answers at that score:
        // af::max's own index need not be that one.
        const af::array best_number =
            af::tile(af::min(af::select(right && score == best, number, static_cast<double>(m)), 1), 1, width);
        const af::array ahead = counted && (score > best || (score == best && number < best_number));
        ranks(own) = (af::sum(ahead.as(f32), 1) + 1.0f) * af::anyTrue(right, 1).as(f32);
    }
    return ranks;
}

// `operation` names the caller in the record of what is read from the device.
RowSearchResult SearchOnDevice(const af::array& rows, const af::array& candidates, const af::array& row_items,
                               const af::array& candidate_items, const RowSearchSettings& settings,
                               const char* operation) {
    const af::array ranks = BestRanks(rows, candidates, row_items, candidate_items, settings);
    const af::array has_answer = ranks > 0.0f;
    af::array totals = af::sum(af::select(has_answer, 1.0f / ranks, 0.0));
    for (const size_t k : settings.ks) {
        totals = af::join(0, totals, af::sum((has_answer && ranks <= static_cast<float>(k)).as(f32)));
    }
    totals.eval();
    std::vector<float> values(settings.ks.size() + 1);
    MaterializeArrayFireToHost(totals, values.data(), ArrayFireHostSyncCategory::MetricScalarReadback, operation,
                               "arrayfire_aggregate_vector", "bounded_metric_readback",
                               "reciprocal_rank_sum,rows_found_at_each_k");
    RowSearchResult result;
    result.rows = static_cast<size_t>(rows.dims(0));
    result.reciprocal_rank_sum = values[0];
    for (size_t i = 1; i < values.size(); ++i) result.found.push_back(static_cast<size_t>(std::llround(values[i])));
    return result;
}

void ValidateSearchInputs(const Tensor& rows, const Tensor& candidates, const Tensor& row_items,
                          const Tensor& candidate_items, const RowSearchSettings& settings) {
    if (rows.GetDataType() != DataType::Float32 || candidates.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("a row search takes Float32 rows and candidates");
    }
    if (FlattenedEmbeddingDim(rows) != FlattenedEmbeddingDim(candidates)) {
        throw std::invalid_argument("a row search needs as many numbers in a row as in a candidate");
    }
    const size_t row_count = rows.Shape()[0], candidate_count = candidates.Shape()[0];
    if (row_count > kMostSearchRows || candidate_count > kMostSearchRows) {
        throw std::invalid_argument("a row search takes at most " + std::to_string(kMostSearchRows) + " rows");
    }
    if (settings.leave_out_self && row_count != candidate_count) {
        throw std::invalid_argument("a row search that leaves the row itself out needs its rows as the candidates");
    }
    const DataType type = row_items.GetDataType();
    if (type != candidate_items.GetDataType() || (type != DataType::Int64 && type != DataType::Int32) ||
        !TensorIsBatchVector(row_items, row_count) || !TensorIsBatchVector(candidate_items, candidate_count)) {
        throw std::invalid_argument("a row search takes item numbers of one type, Int64 or Int32, one for each row "
                                    "and one for each candidate");
    }
    if (settings.ks.empty() || std::find(settings.ks.begin(), settings.ks.end(), size_t{0}) != settings.ks.end()) {
        throw std::invalid_argument("a row search needs one k or more, none of them 0");
    }
}

EmbeddingShape ValidateVerificationInputs(const Tensor& embeddings, const Tensor& class_ids) {
    if (embeddings.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("pair verification embeddings must be Float32");
    }
    const EmbeddingShape shape{embeddings.Shape().empty() ? 0 : embeddings.Shape()[0], FlattenedEmbeddingDim(embeddings)};
    if (shape.batch < 2 || shape.batch > kMostVerificationRows) {
        throw std::invalid_argument("pair verification takes 2 to " + std::to_string(kMostVerificationRows) +
                                    " embeddings, got " + std::to_string(shape.batch));
    }
    const DataType type = class_ids.GetDataType();
    if (!TensorIsBatchVector(class_ids, shape.batch) ||
        (type != DataType::Int64 && type != DataType::Int32 && type != DataType::Float32)) {
        throw std::invalid_argument(
            "pair verification class IDs must be Int64, Int32 or Float32, [batch] or [batch, 1]");
    }
    return shape;
}

// Every pair i < j of the rows: its score (f32), and 1 for one class, 0 for two (u32).
struct ScoredPairs {
    af::array score;
    af::array same;
};

ScoredPairs ScoreEveryPair(const af::array& matrix, const af::array& classes, PairVerificationScore score) {
    const dim_t n = matrix.dims(0);
    const dim_t pairs = n * (n - 1) / 2;
    const bool cosine = score == PairVerificationScore::Cosine;
    const af::array squares = af::sum(matrix * matrix, 1);
    af::array rows = matrix;
    if (cosine) {
        const af::array length = af::max(af::sqrt(squares), static_cast<double>(CosineDenseLayer::kNormFloor));
        rows = matrix / af::tile(length, 1, static_cast<unsigned>(matrix.dims(1)));
        rows.eval();
    }
    ScoredPairs all{af::array(pairs, f32), af::array(pairs, u32)};
    const dim_t block = std::max<dim_t>(1, static_cast<dim_t>(kVerificationBlockValues) / n);
    dim_t filled = 0;
    // Rows [first, end) against the rows from `first` on; the last row has none after it.
    for (dim_t first = 0; first < n - 1; first += block) {
        const dim_t end = std::min(first + block, n - 1);
        const unsigned height = static_cast<unsigned>(end - first), width = static_cast<unsigned>(n - first);
        const af::seq own(static_cast<double>(first), static_cast<double>(end - 1));
        const af::seq from(static_cast<double>(first), static_cast<double>(n - 1));
        af::array values = DeviceMatMulNT(rows(own, af::span), rows(from, af::span));
        if (!cosine) {
            const af::array squared = af::tile(squares(own), 1, width) +
                                      af::tile(af::transpose(squares(from)), height) - 2.0 * values;
            values = -af::sqrt(af::max(squared, 0.0));  // rounding can put it just below 0
        }
        const af::array same =
            af::tile(classes(own), 1, width) == af::tile(af::transpose(classes(from)), height);
        const af::dim4 grid(height, width);
        const af::array later = af::where(af::range(grid, 1, s32) > af::range(grid, 0, s32));
        const af::seq at(static_cast<double>(filled), static_cast<double>(filled + later.elements() - 1));
        all.score(at) = af::lookup(af::flat(values).as(f32), later);
        all.same(at) = af::lookup(af::flat(same).as(u32), later);
        filled += later.elements();
    }
    return all;
}

void ReadVerification(const af::array& values, void* destination, const char* what) {
    values.eval();
    MaterializeArrayFireToHost(values, destination, ArrayFireHostSyncCategory::MetricScalarReadback,
                               kPairVerificationOperation, "arrayfire_aggregate_vector", "bounded_metric_readback",
                               what);
}

PairScoreBins CountScores(const ScoredPairs& pairs, PairVerificationScore score, size_t steps) {
    PairScoreBins bins;
    if (score == PairVerificationScore::Cosine) {
        bins.from = -1.0;
        bins.to = 1.0;
    } else {
        float ends[2] = {};
        ReadVerification(af::join(0, af::min(pairs.score, 0), af::max(pairs.score, 0)), ends, "lowest,highest score");
        bins.from = ends[0];
        bins.to = ends[1];
    }
    const double per_score = bins.to > bins.from ? static_cast<double>(steps) / (bins.to - bins.from) : 0.0;
    // Each pair's step, the pairs of one class after the others: one count of
    // whole numbers for both.
    const af::array step =
        af::clamp(af::floor((pairs.score - bins.from) * per_score), 0.0, static_cast<double>(steps - 1));
    const af::array counts = af::histogram(step + pairs.same.as(f32) * static_cast<double>(steps),
                                           static_cast<unsigned>(2 * steps), 0.0, static_cast<double>(2 * steps));
    std::vector<uint32_t> found(2 * steps);
    ReadVerification(counts.as(u32), found.data(), "pairs in each score step");
    bins.other.assign(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(steps));
    bins.same.assign(found.begin() + static_cast<std::ptrdiff_t>(steps), found.end());
    return bins;
}

PairVerificationResult MeasureVerification(ScoredPairs pairs) {
    const auto& read = ReadVerification;
    const dim_t count = pairs.score.elements();
    uint32_t same_count = 0;
    read(af::sum(pairs.same), &same_count, "same_pairs");
    const long long same = same_count, other = static_cast<long long>(count) - same;
    if (same == 0) {
        throw std::invalid_argument(
            "pair verification needs a pair of rows of the same class: no class here has two rows");
    }
    if (other == 0) {
        throw std::invalid_argument(
            "pair verification needs a pair of rows of different classes: all rows are of one class");
    }

    af::array scores, same_flags;
    af::sort(scores, same_flags, pairs.score, pairs.same, 0, false);
    pairs = ScoredPairs{};
    // The operating points: the last pair of each run of equal scores, with the
    // pairs accepted up to it. (Compared, not subtracted: a device that flushes
    // tiny numbers to 0 would join two scores near 0.)
    const double last = static_cast<double>(count - 1);
    af::array ends = af::constant(last, 1, u32);
    const af::array runs = af::where(scores(af::seq(0.0, last - 1.0)) != scores(af::seq(1.0, last)));
    if (runs.elements() > 0) ends = af::join(0, runs, ends);
    const dim_t points = ends.elements();
    const af::array hits = af::lookup(af::accum(same_flags), ends).as(s64);
    const af::array false_accepts = ends.as(s64) + 1LL - hits;
    const af::array misses = same - hits;
    const af::array point_scores = af::lookup(scores, ends);

    // Whole numbers throughout, so that equal rates compare equal: P_fa <
    // P_miss is false_accepts * same < misses * other, true up to the crossing
    // and false from it on.
    const af::array before = af::sum((false_accepts * same < misses * other).as(u32)).as(s64);
    const af::array least = af::min(misses * other + kFalseAcceptWeight * false_accepts * same, 0);
    long long found[2] = {};
    read(af::join(0, before, least), found, "points_before_the_crossing,least_cost");

    const long long k = found[0];
    const unsigned near_k[3] = {static_cast<unsigned>(k > 0 ? k - 1 : 0), static_cast<unsigned>(k),
                                static_cast<unsigned>(std::min<long long>(k + 1, points - 1))};
    const af::array at(3, near_k);
    float score_at[3] = {};
    long long counts[6] = {};
    read(af::lookup(point_scores, at), score_at, "scores around the crossing");
    read(af::join(0, af::lookup(false_accepts, at), af::lookup(misses, at)), counts,
         "false_accepts,misses around the crossing");

    const double same_total = static_cast<double>(same), other_total = static_cast<double>(other);
    // Before the first point is the one that accepts none: P_fa 0, P_miss 1.
    const double false_j = k > 0 ? static_cast<double>(counts[0]) / other_total : 0.0;
    const double miss_j = k > 0 ? static_cast<double>(counts[3]) / same_total : 1.0;
    const double false_k = static_cast<double>(counts[1]) / other_total;
    const double miss_k = static_cast<double>(counts[4]) / same_total;
    const double along = (miss_j - false_j) / ((miss_j - false_j) + (false_k - miss_k));
    // The lowest point has no score below it: near_k[2] is then k itself.
    const double threshold_j = 0.5 * (static_cast<double>(score_at[0]) + static_cast<double>(score_at[1]));
    const double threshold_k = 0.5 * (static_cast<double>(score_at[1]) + static_cast<double>(score_at[2]));

    PairVerificationResult result;
    result.same_pairs = static_cast<size_t>(same);
    result.other_pairs = static_cast<size_t>(other);
    result.equal_error_rate = false_j + along * (false_k - false_j);
    result.threshold = k > 0 ? threshold_j + along * (threshold_k - threshold_j) : threshold_k;
    result.min_detection_cost = std::min(1.0, static_cast<double>(found[1]) / (same_total * other_total));
    return result;
}

} // namespace

PairMetricResult
ComputePairDistanceMetrics(const Tensor& embedding_a, const Tensor& embedding_b,
                           const Tensor& pair_label,
                           MetricLearningLabelConvention convention,
                           double threshold) {
    const EmbeddingShape shape = ValidatePairInputs(
        embedding_a, embedding_b, pair_label, convention, threshold);
    return OnDevice(kPairMetricOperation, [&] {
        return ComputePairArrayFire(embedding_a, embedding_b, pair_label,
                                    convention, threshold, shape);
    });
}

RetrievalMetricResult ComputeRetrievalMetrics(const Tensor& embeddings,
                                              const Tensor& class_ids,
                                              size_t k) {
    const EmbeddingShape shape =
        ValidateRetrievalInputs(embeddings, class_ids, k);
    // A row's own class among its nearest other rows, at k and at 1.
    const RowSearchSettings settings{SearchScore::Distance, true, {std::min(k, shape.batch - 1), 1}};
    const RowSearchResult search = OnDevice(kRetrievalMetricOperation, [&] {
        ValidateExactClassIds(class_ids, "retrieval class IDs",
                              "MetricLearning::Retrieval::ClassIdValidation");
        const af::array matrix = EmbeddingMatrix(embeddings, shape);
        const af::array classes = af::flat(class_ids.GetSemanticArray()).as(s64);
        return SearchOnDevice(matrix, matrix, classes, classes, settings, kRetrievalMetricOperation);
    });
    const double rows = static_cast<double>(shape.batch);
    RetrievalMetricResult result;
    result.query_count = shape.batch;
    result.k = settings.ks[0];
    result.recall_at_k = static_cast<double>(search.found[0]) / rows;
    result.mean_reciprocal_rank = search.reciprocal_rank_sum / rows;
    result.nearest_neighbor_class_agreement = static_cast<double>(search.found[1]) / rows;
    return result;
}

RowSearchResult SearchRows(const Tensor& rows, const Tensor& candidates, const Tensor& row_items,
                           const Tensor& candidate_items, const RowSearchSettings& settings) {
    ValidateSearchInputs(rows, candidates, row_items, candidate_items, settings);
    return OnDevice(kRowSearchOperation, [&] {
        const auto matrix = [](const Tensor& t) {
            return EmbeddingMatrix(t, {t.Shape()[0], FlattenedEmbeddingDim(t)});
        };
        return SearchOnDevice(matrix(rows), matrix(candidates), af::flat(row_items.GetSemanticArray()),
                              af::flat(candidate_items.GetSemanticArray()), settings, kRowSearchOperation);
    });
}

PairVerificationResult ComputePairVerification(const Tensor& embeddings,
                                               const Tensor& class_ids,
                                               PairVerificationScore score,
                                               size_t score_bins) {
    const EmbeddingShape shape = ValidateVerificationInputs(embeddings, class_ids);
    if (score_bins > kMostScoreBins) {
        throw std::invalid_argument("pair verification counts scores in 1 to " + std::to_string(kMostScoreBins) +
                                    " steps, got " + std::to_string(score_bins));
    }
    return OnDevice(kPairVerificationOperation, [&] {
        ValidateExactClassIds(class_ids, "pair verification class IDs",
                              "MetricLearning::PairVerification::ClassIdValidation");
        const af::array matrix = EmbeddingMatrix(embeddings, shape);
        if (CountInvalid(af::isNaN(matrix) || af::isInf(matrix), "MetricLearning::PairVerification::EmbeddingValidation",
                         "embedding values that are not finite") != 0) {
            throw std::invalid_argument("pair verification embeddings must be finite: a value is NaN or infinite");
        }
        const af::array classes = af::flat(class_ids.GetSemanticArray()).as(s64);
        ScoredPairs pairs = ScoreEveryPair(matrix.as(DeviceHasDouble() ? f64 : f32), classes, score);
        if (CountInvalid(af::isNaN(pairs.score) || af::isInf(pairs.score),
                         "MetricLearning::PairVerification::ScoreValidation", "scores that are not finite") != 0) {
            throw std::invalid_argument("pair verification embeddings are too large: a pair's score is not finite");
        }
        PairScoreBins bins;
        if (score_bins > 0) bins = CountScores(pairs, score, score_bins);
        PairVerificationResult result = MeasureVerification(std::move(pairs));
        result.scores = std::move(bins);
        return result;
    });
}

PairRowScores ComputePairRowScores(const Tensor& embedding_a,
                                   const Tensor& embedding_b,
                                   bool with_cosine) {
    constexpr const char* operation = "MetricLearning::PairScoreOutput";
    if (embedding_a.Shape() != embedding_b.Shape()) {
        throw std::invalid_argument(
            "PairScoreOutput embeddings must have identical shapes");
    }
    const auto& shape = embedding_a.Shape();
    const size_t rows = shape.empty() ? 0 : shape[0];
    if (rows == 0) {
        throw std::invalid_argument("PairScoreOutput embeddings cannot be empty");
    }
    const size_t dim = FlattenedEmbeddingDim(embedding_a);
    const std::vector<double> values = OnDevice(operation, [&] {
        const af::dtype type = DeviceHasDouble() ? f64 : f32;
        const af::array left =
            embedding_a.Reshape({rows, dim}).GetSemanticArray().as(type);
        const af::array right =
            embedding_b.Reshape({rows, dim}).GetSemanticArray().as(type);
        const af::array difference = left - right;
        af::array out = af::sqrt(af::sum(difference * difference, 1));
        if (with_cosine) {
            const af::array left_norm = af::sqrt(af::sum(left * left, 1));
            const af::array right_norm = af::sqrt(af::sum(right * right, 1));
            const af::array zero = (left_norm == 0.0) || (right_norm == 0.0);
            const af::array cosine =
                af::select(zero, af::constant(0.0, zero.dims(), type),
                           af::sum(left * right, 1) / (left_norm * right_norm));
            out = af::join(0, out, cosine, af::sum(zero.as(type)));
        }
        return DeviceToHostValues(out, operation);
    });
    PairRowScores scores;
    scores.distances.assign(values.begin(), values.begin() + rows);
    if (with_cosine) {
        if (values.back() != 0.0) {
            throw std::invalid_argument(
                "PairScoreOutput cosine similarity requires non-zero embeddings");
        }
        scores.cosines.assign(values.begin() + rows, values.begin() + 2 * rows);
    }
    return scores;
}

} // namespace cyxwiz
