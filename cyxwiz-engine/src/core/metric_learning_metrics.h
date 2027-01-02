#pragma once

#include "metric_learning_batch.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyxwiz {

struct PairMetricResult {
    size_t pair_count = 0;
    double threshold = 0.0;
    double accuracy = 0.0;
    double positive_distance_mean = 0.0;
    double negative_distance_mean = 0.0;
    size_t positive_count = 0;
    size_t negative_count = 0;
    // The threshold and the two means are cosines (a pair at or above the
    // threshold is one class), not distances (at or below it).
    bool cosine = false;
};

struct RetrievalMetricResult {
    size_t query_count = 0;
    size_t k = 0;
    double recall_at_k = 0.0;
    double mean_reciprocal_rank = 0.0;
    double nearest_neighbor_class_agreement = 0.0;
};

// Metric-learning evaluation runs on the ArrayFire device (TOFIX140; the CPU
// is ArrayFire's CPU backend): embeddings of any rank [batch, ...features],
// results read back once as a few aggregates.

size_t FlattenedEmbeddingDim(const Tensor& embeddings);

// One id of a [batch] / [batch, 1] Int64 / Int32 / exact-integer Float32
// tensor, read on the host (output metadata).
int64_t ClassIdAt(const Tensor& class_ids, size_t row);

PairMetricResult
ComputePairDistanceMetrics(const Tensor& embedding_a, const Tensor& embedding_b,
                           const Tensor& pair_label,
                           MetricLearningLabelConvention convention,
                           double threshold);

// For each row, the rows of its class among all others, the nearest first
// (SearchRows by distance, the row itself left out).
RetrievalMetricResult ComputeRetrievalMetrics(const Tensor& embeddings,
                                              const Tensor& class_ids,
                                              size_t k);

enum class SearchScore {
    DotProduct,  // the highest first
    Distance,    // the least Euclidean distance first
};

struct RowSearchSettings {
    SearchScore score = SearchScore::DotProduct;
    bool leave_out_self = false;  // the rows are the candidates; row i does not search itself
    std::vector<size_t> ks;       // a right answer among the first k, for each of these
    // The scores worked out at a time (one row's at the least). The result does
    // not depend on it; the memory does.
    size_t block_scores = size_t{4} << 20;
};

struct RowSearchResult {
    size_t rows = 0;
    std::vector<size_t> found;         // for each k, the rows with a right answer among their first k
    double reciprocal_rank_sum = 0.0;  // 1 / the best right answer's rank, 0 for a row without one
};

// For each row, ranks every candidate by its score and finds the best of its
// right answers: the candidates of the row's own item. On the device, a block of
// rows at a time, so the memory grows with the block and not with rows x
// candidates: 4 bytes a score, three such arrays at once at the most (48 MB for
// 4 M scores), beside 4 bytes a row.
//
// Equal scores: the candidate with the lower number comes first, right or wrong.
// So a model that gives every row the same numbers finds the candidates in their
// own order for every row, and k of N rows of N different items among the first
// k: what luck gives. Taking a right answer first would call that model perfect.
//
// A score that is not a number belongs to no rank: that candidate is no answer,
// and a row that is not a number finds nothing.
//
// Rows and candidates: Float32 [N, ...features], up to 16777216 each. Item
// numbers: [N] or [N, 1], Int64 or Int32, one type for both. Throws
// std::invalid_argument for anything else.
RowSearchResult SearchRows(const Tensor& rows, const Tensor& candidates, const Tensor& row_items,
                           const Tensor& candidate_items, const RowSearchSettings& settings);

// Per pair row of two [N, ...features] batches: the Euclidean distance and,
// when asked, the cosine similarity (zero vectors refused), computed on the
// device in float64 where it has it and downloaded once.
struct PairRowScores {
    std::vector<double> distances;
    std::vector<double> cosines;
};
PairRowScores ComputePairRowScores(const Tensor& embedding_a,
                                   const Tensor& embedding_b,
                                   bool with_cosine);

// How well one threshold on a pair's score tells "one class" from "two
// classes": the measures of speaker and face verification, where the classes
// tested need not be the ones trained.
enum class PairVerificationScore {
    Cosine,            // a row shorter than CosineDenseLayer::kNormFloor scores as that layer does
    NegativeDistance,  // minus the Euclidean distance
};

// How many pairs score in each of `same.size()` equal steps from `from` to
// `to`: the picture of the scores. A step holds its lower edge; the last one
// holds `to` too.
struct PairScoreBins {
    double from = 0.0;
    double to = 0.0;
    std::vector<uint64_t> same;   // pairs of rows of one class
    std::vector<uint64_t> other;  // pairs of rows of two classes
    bool Empty() const { return same.empty(); }
};

struct PairVerificationResult {
    size_t same_pairs = 0;   // pairs of rows of one class
    size_t other_pairs = 0;  // pairs of rows of two classes
    double equal_error_rate = 0.0;
    double threshold = 0.0;  // a pair scoring this or more is taken for one class
    double min_detection_cost = 0.0;
    PairScoreBins scores;    // when asked for
};

// Compares every pair of rows i < j of [N, ...features] embeddings, N(N-1)/2 of
// them, on the device. A pair's score is higher the more alike its rows are; it
// is worked out in float64 where the device has it and kept as float32, and
// pairs with equal float32 scores are accepted together or not at all.
//
// An operating point accepts the pairs that score s or more, for each distinct
// score s, and one more point accepts none. At a point,
//     P_fa   = accepted pairs of two classes / other_pairs,
//     P_miss = refused pairs of one class / same_pairs.
// Going down the scores P_fa rises from 0 to 1 and P_miss falls from 1 to 0.
//
// equal_error_rate: let k be the first point with P_fa >= P_miss and j the one
// before it. On the straight line from (P_fa, P_miss) at j to that at k, the
// value where the two are equal (the ROC curve's crossing, as scikit-learn's
// points joined by lines give it). At point k itself when they are equal there.
//
// threshold: a point's threshold lies halfway between its score and the next
// lower one (the lowest point's is its score); this is the value as far along
// from j's to k's as the crossing is, or k's when j accepts none.
//
// min_detection_cost: the least, over all points, of
//     (0.01 P_miss + 0.99 P_fa) / 0.01
// the NIST detection cost for P_target 0.01 and both costs 1, divided by what
// accepting nothing costs, so it is never above 1.
//
// class_ids: [N] or [N, 1], Int64, Int32 or exact-integer Float32. Throws
// std::invalid_argument when no two rows share a class, when all rows are of
// one class, for a value that is not finite and for more than 32768 rows. The
// products are made in blocks of 4 M values; what grows with the pairs is their
// scores and the sort, by count about 300 MB at N = 4096 (8.4 M pairs).
//
// score_bins: with 1 to 4096, `scores` counts the pairs in that many steps:
// from -1 to 1 for the cosine, from the lowest score to the highest for the
// distance (all in the first step when every pair scores the same).
PairVerificationResult ComputePairVerification(const Tensor& embeddings,
                                               const Tensor& class_ids,
                                               PairVerificationScore score,
                                               size_t score_bins = 0);

} // namespace cyxwiz
