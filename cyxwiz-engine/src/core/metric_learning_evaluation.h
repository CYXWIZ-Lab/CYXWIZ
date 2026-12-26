#pragma once

// Pair / Retrieval Metrics (TOFIX140 A5): one evaluation pass over the plain
// rows of a partition. Each row goes through the model once (the caller's
// forward, in eval mode: ForwardEmbeddings); the embeddings stay on the device
// with their class ids and are scored with metric_learning_metrics:
//   pair metrics      over every pair of the rows (TOFIX251 251.21e): the equal
//                     error rate, its threshold and the detection cost; or over
//                     the seeded pairs of each batch (SelectBatchPairs, keyed
//                     by the DataLoader seed), at a typed threshold. Compared
//                     by distance or by cosine;
//   retrieval metrics leave-one-out over all collected rows (recall@k, MRR,
//                     1-NN class agreement).
// Embeddings of a Cosine Embedding model are L2-normalised first, so Euclidean
// ranking is cosine ranking; for the retrieval so are those of a model trained
// with an Angular Margin Loss, which compares directions.

#include "dataset_batcher.h"
#include "metric_learning_metrics.h"
#include "pair_scores.h"
#include "run_measure.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

struct MetricEvaluationSpec {
    bool pair_metrics = false;
    double pair_threshold = 0.5;  // a distance, or a cosine; the pairs of each batch only
    bool every_pair = false;
    bool pair_cosine = false;
    size_t score_bins = 0;        // every pair: the scores counted in this many steps too
    bool retrieval_metrics = false;
    size_t retrieval_k = 10;
    bool normalize = false;            // rows of length 1 for the pairs and the retrieval
    bool normalize_retrieval = false;  // for the retrieval alone
    // Also give every row the class of its nearest other row (Test step).
    bool nearest_neighbours = false;
    uint64_t pair_seed = 0;
    size_t max_rows = 4096;
};

struct MetricEvaluation {
    size_t rows = 0;
    size_t classes = 0;      // the classes with a row among them
    // More rows than max_rows: max_rows of them were used, spread evenly over
    // the part for every pair, else the first ones.
    bool truncated = false;
    std::optional<PairMetricResult> pair;
    // Every pair of the rows; none, with `verification_note`, when no two rows
    // share a class, all share one, or a row is not finite.
    std::optional<PairVerificationResult> verification;
    std::string verification_note;
    std::optional<RetrievalMetricResult> retrieval;
    std::vector<int64_t> class_ids;
    // nearest_neighbours: the class of each row's nearest other row.
    std::vector<int64_t> nearest_classes;
};

// The spec a compiled graph asks for: its Pair / Retrieval Metrics nodes, the
// Cosine Embedding normalisation, the DataLoader seed for the pairs.
MetricEvaluationSpec MetricEvaluationSpecFor(const TrainingConfiguration& config);

// One line for the Console: "pair accuracy 0.91 (threshold 0.5, 240 pairs),
// Recall@10 0.97, MRR 0.88, 1-NN 0.85 over 240 rows".
std::string DescribeMetricEvaluation(const MetricEvaluation& evaluation);

// Rows from `rows` (reset first; read to the end of its current phase).
// `stopped`, when set, is asked before each batch; a true answer ends the pass
// with what it has, which is not the part's.
MetricEvaluation EvaluateMetricLearning(IBatcher& rows,
                                        const std::function<Tensor(const Batch&)>& forward,
                                        const MetricEvaluationSpec& spec,
                                        const std::function<bool()>& stopped = {});

// The equal error rate of an evaluation as the run's measure
// (EqualErrorRateMeasure): "9.4 % (threshold 0.37, 7140 pairs)", with the
// threshold and the detection cost as its figures.
RunMeasureValue MeasureValueOf(const MetricEvaluation& evaluation, const TrainingConfiguration& config);
// The same as the pairs' scores (spec.score_bins steps); nullopt without an
// equal error rate.
std::optional<PairScores> PairScoresOf(const MetricEvaluation& evaluation, const TrainingConfiguration& config);
// Whether the threshold of a test with `now` is one for the model trained with
// `trained`: every pair of the same layer's rows, compared in the same way.
bool GivesTheModelsThreshold(const TrainingConfiguration& trained, const TrainingConfiguration& now);

// Embedding Output: the embeddings of each part's rows, written to one Parquet
// file: e0 .. e(D-1) and, with metadata, class (int64), partition (string) and
// row (position in the partition). Returns the number of rows written; throws
// on failure.
struct EmbeddingExportPart {
    std::string partition;
    IBatcher* rows = nullptr;
    BatcherPhase phase = BatcherPhase::Train;
    // Images and recordings: the Train part's items as validation prepares
    // them, without random augmentation (rows of a table have none).
    bool as_validation_prepares = false;
};
size_t WriteEmbeddingsParquet(const std::vector<EmbeddingExportPart>& parts,
                              const std::function<Tensor(const Batch&)>& forward,
                              bool include_metadata,
                              const std::string& path);

// The same over embeddings already collected ([n, d]) and their class ids;
// pairs as {first row, second row, similar}, not read for every pair.
MetricEvaluation EvaluateMetricEmbeddings(const Tensor& embeddings,
                                          std::vector<int64_t> class_ids,
                                          const std::vector<std::array<int, 3>>& pairs,
                                          const MetricEvaluationSpec& spec);

}  // namespace cyxwiz
