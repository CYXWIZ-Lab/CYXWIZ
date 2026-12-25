#include "metric_learning_evaluation.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_host_values.h"
#include "arrow_dataset.h"
#include "class_part_counts.h"
#include "fused_work_limit.h"
#include "graph_compiler.h"

#include <arrayfire.h>
#include <arrow/api.h>

#include "metric_learning_mining.h"
#include "metric_learning_sampling.h"

#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

// Each row at length 1; a row of zeros stays one.
Tensor UnitRows(const Tensor& embeddings) {
    const af::array rows = embeddings.GetArrayRowMajor2D().as(DeviceHasDouble() ? f64 : f32);
    af::array length = af::sqrt(af::sum(rows * rows, 1));
    length = af::select(length > 0.0, length, 1.0);
    af::array unit = (rows / af::tile(length, 1, static_cast<unsigned>(rows.dims(1)))).as(f32);
    unit.eval();
    return Tensor::FromArrayRowMajor2D(unit);
}

// Rows `rows` of [n, d], in that order.
Tensor RowsAt(const Tensor& embeddings, const std::vector<int32_t>& rows) {
    const af::array index(static_cast<dim_t>(rows.size()), rows.data());
    af::array picked = af::lookup(embeddings.GetArrayRowMajor2D(), index, 0);
    picked.eval();
    return Tensor::FromArrayRowMajor2D(picked);
}

// The pairs judged by their cosine: one class at or above `threshold`. A row
// of zeros has a cosine of 0 with every row.
PairMetricResult CosinePairs(const Tensor& first, const Tensor& second, const std::vector<float>& similar,
                             double threshold) {
    const af::array cosine =
        af::flat(af::sum(UnitRows(first).GetArrayRowMajor2D() * UnitRows(second).GetArrayRowMajor2D(), 1));
    const af::array same(static_cast<dim_t>(similar.size()), similar.data());
    const af::array right = ((cosine >= threshold) == (same > 0.5)).as(f32);
    const af::array sums =
        af::join(0, af::sum(right), af::sum(same), af::sum(cosine * same), af::sum(cosine * (1.0 - same)));
    sums.eval();
    float read[4] = {};
    MaterializeArrayFireToHost(sums, read, ArrayFireHostSyncCategory::MetricScalarReadback,
                               "MetricLearning::CosinePairs", "arrayfire_aggregate_vector", "bounded_metric_readback",
                               "right,same,cosine sums");
    PairMetricResult result;
    result.cosine = true;
    result.threshold = threshold;
    result.pair_count = similar.size();
    result.positive_count = static_cast<size_t>(std::lround(read[1]));
    result.negative_count = result.pair_count - result.positive_count;
    result.accuracy = static_cast<double>(read[0]) / static_cast<double>(result.pair_count);
    if (result.positive_count > 0) result.positive_distance_mean = read[2] / static_cast<double>(result.positive_count);
    if (result.negative_count > 0) result.negative_distance_mean = read[3] / static_cast<double>(result.negative_count);
    return result;
}

// The rows' class numbers: one per row, or the class of a one-hot row.
std::vector<int64_t> RowClasses(const Tensor& labels, size_t rows) {
    const auto& shape = labels.Shape();
    if (shape.size() != 2 || shape[0] != rows || shape[1] < 2) return ReadBatchClassIds(labels, rows);
    af::array highest, at;
    // Along dim 0: with an index, dim 1 reads only part of a row on oneAPI.
    af::max(highest, at, labels.GetArrayRowMajor2D().T(), 0);
    return ReadBatchClassIds(Tensor::FromRowMajorFlatArray(af::flat(at).as(s32), {rows}), rows);
}

constexpr size_t kItemsAtATime = 64;

// `items`, `at_a_time` of them a batch, as an evaluation prepares them.
void ForItems(IBatcher& rows, const std::vector<size_t>& items, size_t at_a_time,
              const std::function<bool(const Batch&)>& visit) {
    for (size_t begin = 0; begin < items.size(); begin += at_a_time) {
        const std::vector<size_t> chunk(
            items.begin() + static_cast<std::ptrdiff_t>(begin),
            items.begin() + static_cast<std::ptrdiff_t>(std::min(items.size(), begin + at_a_time)));
        const auto batch = rows.GetSourceSamples(chunk);
        if (!batch || !batch->IsValid()) throw std::runtime_error("the items of the part could not be read by number");
        if (!visit(*batch)) return;
    }
}

// Whether row `row` of `total` is one of `most` spread evenly over them.
bool SpreadRow(size_t row, size_t total, size_t most) {
    return total <= most || (row + 1) * most / total > row * most / total;
}

// The class of each row's nearest other row (squared Euclidean; ties to the
// lowest index).
std::vector<int64_t> NearestClasses(const Tensor& rows, const std::vector<int64_t>& class_ids) {
    const size_t n = class_ids.size(), d = rows.Shape().at(1);
    const float* embeddings = rows.ReadData<float>();
    std::vector<int64_t> nearest(n, -1);
    for (size_t i = 0; i < n; ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            double distance = 0.0;
            for (size_t k = 0; k < d; ++k) {
                const double diff = static_cast<double>(embeddings[i * d + k]) - embeddings[j * d + k];
                distance += diff * diff;
            }
            if (distance < best) {
                best = distance;
                nearest[i] = class_ids[j];
            }
        }
    }
    return nearest;
}

}  // namespace

MetricEvaluationSpec MetricEvaluationSpecFor(const TrainingConfiguration& config) {
    MetricEvaluationSpec spec;
    spec.pair_metrics = config.pair_metrics;
    spec.pair_threshold = config.pair_metric_threshold;
    spec.retrieval_metrics = config.retrieval_metrics;
    spec.retrieval_k = config.retrieval_k;
    spec.every_pair = config.pair_every_pair;
    spec.pair_cosine = config.pair_cosine;
    spec.normalize = config.loss_type == gui::NodeType::CosineEmbeddingLoss;
    spec.normalize_retrieval = config.loss_type == gui::NodeType::AngularMarginLoss;
    for (const CompiledLoss& loss : config.losses)
        spec.normalize_retrieval = spec.normalize_retrieval || loss.type == gui::NodeType::AngularMarginLoss;
    spec.pair_seed = static_cast<uint64_t>(std::max(config.dataloader_seed, 0));
    return spec;
}

std::string DescribeMetricEvaluation(const MetricEvaluation& evaluation) {
    std::string text;
    if (evaluation.pair) {
        text += fmt::format("pair accuracy {:.4f} (threshold {:g}, {} pairs; mean {} same {:.4f} / other {:.4f})",
                            evaluation.pair->accuracy, evaluation.pair->threshold, evaluation.pair->pair_count,
                            evaluation.pair->cosine ? "cosine" : "distance", evaluation.pair->positive_distance_mean,
                            evaluation.pair->negative_distance_mean);
    }
    if (!text.empty() && (evaluation.verification || !evaluation.verification_note.empty())) text += ", ";
    if (evaluation.verification) {
        text += fmt::format("equal error rate {:.4f} (threshold {:.4f}, {} pairs; detection cost {:.4f})",
                            evaluation.verification->equal_error_rate, evaluation.verification->threshold,
                            evaluation.verification->same_pairs + evaluation.verification->other_pairs,
                            evaluation.verification->min_detection_cost);
    } else if (!evaluation.verification_note.empty()) {
        text += "no equal error rate (" + evaluation.verification_note + ")";
    }
    if (evaluation.retrieval) {
        if (!text.empty()) text += ", ";
        text += fmt::format("Recall@{} {:.4f}, MRR {:.4f}, 1-NN {:.4f}", evaluation.retrieval->k,
                            evaluation.retrieval->recall_at_k, evaluation.retrieval->mean_reciprocal_rank,
                            evaluation.retrieval->nearest_neighbor_class_agreement);
    }
    text += fmt::format(" over {} rows{}", evaluation.rows, evaluation.truncated ? " (capped)" : "");
    return text;
}

bool GivesTheModelsThreshold(const TrainingConfiguration& trained, const TrainingConfiguration& now) {
    const auto over_every_pair = [](const TrainingConfiguration& c) { return c.pair_metrics && c.pair_every_pair; };
    return over_every_pair(trained) && over_every_pair(now) && trained.pair_cosine == now.pair_cosine &&
           trained.embedding_node_id == now.embedding_node_id;
}

std::optional<PairScores> PairScoresOf(const MetricEvaluation& evaluation, const TrainingConfiguration& config) {
    if (!evaluation.verification) return std::nullopt;
    const PairVerificationResult& result = *evaluation.verification;
    PairScores out;
    out.cosine = config.pair_cosine;
    out.people = OverRecordings(config);
    out.rows = evaluation.rows;
    out.classes = evaluation.classes;
    out.same_pairs = result.same_pairs;
    out.other_pairs = result.other_pairs;
    out.equal_error_rate = result.equal_error_rate;
    out.threshold = out.cosine ? result.threshold : -result.threshold;
    out.min_detection_cost = result.min_detection_cost;
    out.from = result.scores.from;
    out.to = result.scores.to;
    out.same = result.scores.same;
    out.other = result.scores.other;
    if (!out.cosine) {
        // A distance's score is minus the distance: its steps the other way round.
        out.from = -result.scores.to;
        out.to = -result.scores.from;
        std::reverse(out.same.begin(), out.same.end());
        std::reverse(out.other.begin(), out.other.end());
    }
    return out;
}

RunMeasureValue MeasureValueOf(const MetricEvaluation& evaluation, const TrainingConfiguration& config) {
    RunMeasureValue out;
    if (!evaluation.verification) {
        out.note = evaluation.verification_note;
        return out;
    }
    const RunMeasure measure = EqualErrorRateMeasure(config);
    const PairVerificationResult& result = *evaluation.verification;
    const ClassWords words = ClassWordsFor(OverRecordings(config));
    // A distance's score is minus the distance: the threshold as it is typed
    // and read on screen.
    const double threshold = config.pair_cosine ? result.threshold : -result.threshold;
    const std::string threshold_text = config.pair_cosine ? fmt::format("{:.2f}", threshold) : fmt::format("{:.3g}", threshold);
    const std::string pairs =
        GroupedWork(static_cast<std::uint64_t>(result.same_pairs + result.other_pairs)) + " pairs";
    out.value = result.equal_error_rate;
    out.text = MeasureText(measure, result.equal_error_rate) + " (threshold " + threshold_text + ", " + pairs + ")";
    out.detail = std::to_string(evaluation.classes) + " " + (evaluation.classes == 1 ? words.one : words.many) +
                 (measure.held_out_classes ? " not in Train, " : ", ") + pairs;
    if (evaluation.truncated)
        out.note = "The part has more " + std::string(words.items) + " than the pairs are made of: " +
                   std::to_string(evaluation.rows) + " of them, spread evenly over it, were compared.";
    RunMeasureFigure figure;
    figure.key = "threshold";
    figure.value = threshold;
    figure.name = "Threshold";
    figure.text = threshold_text;
    figure.detail = std::string(config.pair_cosine ? "cosine; at or above" : "distance; at or below") + ": the same " +
                    words.one;
    out.figures.push_back(figure);
    figure.key = "min_detection_cost";
    figure.value = result.min_detection_cost;
    figure.name = "Detection cost";
    figure.text = fmt::format("{:.2f}", result.min_detection_cost);
    figure.detail = "P 0.01, as papers report it";
    out.figures.push_back(figure);
    figure = RunMeasureFigure{};
    figure.key = "pairs";
    figure.value = static_cast<double>(result.same_pairs + result.other_pairs);
    out.figures.push_back(std::move(figure));
    return out;
}

MetricEvaluation EvaluateMetricEmbeddings(const Tensor& embeddings, std::vector<int64_t> class_ids,
                                          const std::vector<std::array<int, 3>>& pairs,
                                          const MetricEvaluationSpec& spec) {
    MetricEvaluation result;
    const size_t n = result.rows = class_ids.size();
    result.classes = std::set<int64_t>(class_ids.begin(), class_ids.end()).size();
    if (n == 0) {
        if (spec.pair_metrics && spec.every_pair) result.verification_note = "the part has no rows";
        return result;
    }
    const Tensor unit = spec.normalize || (spec.normalize_retrieval && spec.retrieval_metrics) ? UnitRows(embeddings)
                                                                                                : Tensor();
    const Tensor& compared = spec.normalize ? unit : embeddings;
    const Tensor ids({n}, class_ids.data(), DataType::Int64);

    if (spec.pair_metrics && spec.every_pair) {
        try {
            result.verification = ComputePairVerification(
                compared, ids, spec.pair_cosine ? PairVerificationScore::Cosine : PairVerificationScore::NegativeDistance,
                spec.score_bins);
        } catch (const std::invalid_argument& e) {
            result.verification_note = e.what();
        }
    } else if (spec.pair_metrics && !pairs.empty()) {
        std::vector<int32_t> first(pairs.size()), second(pairs.size());
        std::vector<float> similar(pairs.size()), labels(pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) {
            first[i] = pairs[i][0];
            second[i] = pairs[i][1];
            similar[i] = pairs[i][2] == 1 ? 1.0f : 0.0f;
            labels[i] = 1.0f - similar[i];  // contrastive convention: 0 = similar
        }
        const Tensor a = RowsAt(compared, first), b = RowsAt(compared, second);
        result.pair = spec.pair_cosine
                          ? CosinePairs(a, b, similar, spec.pair_threshold)
                          : ComputePairDistanceMetrics(a, b, Tensor({pairs.size()}, labels.data(), DataType::Float32),
                                                       MetricLearningLabelConvention::ContrastiveZeroSimilarOneDissimilar,
                                                       spec.pair_threshold);
    }

    const Tensor& ranked = spec.normalize || spec.normalize_retrieval ? unit : embeddings;
    if (spec.retrieval_metrics && n >= 2)
        result.retrieval = ComputeRetrievalMetrics(ranked, ids, spec.retrieval_k);

    if (spec.nearest_neighbours && n >= 2) result.nearest_classes = NearestClasses(compared, class_ids);
    result.class_ids = std::move(class_ids);
    return result;
}

size_t WriteEmbeddingsParquet(const std::vector<EmbeddingExportPart>& parts,
                              const std::function<Tensor(const Batch&)>& forward,
                              bool include_metadata,
                              const std::string& path) {
    std::vector<float> embeddings;
    std::vector<int64_t> class_ids, positions;
    std::vector<std::string> partitions;
    size_t d = 0;
    for (const auto& part : parts) {
        if (!part.rows) continue;
        int64_t position = 0;
        const auto add = [&](const Batch& batch) {
            const auto ids = RowClasses(batch.labels, batch.size);
            const Tensor output = forward(batch);
            const auto& shape = output.Shape();
            if (shape.size() != 2 || shape[0] != batch.size || (d != 0 && shape[1] != d)) {
                throw std::runtime_error("Embedding Output needs [N, D] embeddings from the encoder");
            }
            d = shape[1];
            const float* values = output.ReadData<float>();
            embeddings.insert(embeddings.end(), values, values + batch.size * d);
            class_ids.insert(class_ids.end(), ids.begin(), ids.end());
            for (size_t i = 0; i < batch.size; ++i) {
                positions.push_back(position++);
                partitions.push_back(part.partition);
            }
        };
        // One batcher may serve every part: its phase is this part's while it is read.
        part.rows->SetPhase(part.phase);
        std::optional<std::vector<size_t>> items;
        if (part.as_validation_prepares) items = part.rows->PhaseItems();
        if (part.as_validation_prepares && !items) items = part.rows->TrainSourceItems();  // a table's rows
        if (items) {
            ForItems(*part.rows, *items, kItemsAtATime, [&](const Batch& batch) {
                add(batch);
                return true;
            });
        } else {
            part.rows->Reset();
            while (!part.rows->IsEpochComplete()) {
                const Batch batch = part.rows->GetNextBatch();
                if (!batch.IsValid()) break;
                add(batch);
            }
        }
        part.rows->Reset();
    }
    const size_t n = class_ids.size();
    if (n == 0) throw std::runtime_error("Embedding Output found no rows in the chosen partition");

    const auto ok = [](const arrow::Status& status) {
        if (!status.ok()) throw std::runtime_error("Embedding Output: " + status.ToString());
    };
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (size_t k = 0; k < d; ++k) {
        arrow::FloatBuilder builder;
        ok(builder.Reserve(static_cast<int64_t>(n)));
        for (size_t i = 0; i < n; ++i) builder.UnsafeAppend(embeddings[i * d + k]);
        std::shared_ptr<arrow::Array> array;
        ok(builder.Finish(&array));
        fields.push_back(arrow::field("e" + std::to_string(k), arrow::float32()));
        columns.push_back(array);
    }
    if (include_metadata) {
        arrow::Int64Builder classes, rows;
        arrow::StringBuilder names;
        ok(classes.AppendValues(class_ids));
        ok(rows.AppendValues(positions));
        ok(names.AppendValues(partitions));
        std::shared_ptr<arrow::Array> class_array, name_array, row_array;
        ok(classes.Finish(&class_array));
        ok(names.Finish(&name_array));
        ok(rows.Finish(&row_array));
        fields.push_back(arrow::field("class", arrow::int64()));
        fields.push_back(arrow::field("partition", arrow::utf8()));
        fields.push_back(arrow::field("row", arrow::int64()));
        columns.push_back(class_array);
        columns.push_back(name_array);
        columns.push_back(row_array);
    }
    const auto parent = std::filesystem::path(path).parent_path();
    std::error_code ec;
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    const ArrowDataset table(arrow::Table::Make(arrow::schema(fields), columns, static_cast<int64_t>(n)),
                             "embeddings");
    if (!table.ExportParquet(path)) {
        throw std::runtime_error("Embedding Output could not write '" + path + "'");
    }
    return n;
}

MetricEvaluation EvaluateMetricLearning(IBatcher& rows, const std::function<Tensor(const Batch&)>& forward,
                                        const MetricEvaluationSpec& spec, const std::function<bool()>& stopped) {
    std::vector<Tensor> kept;  // on the device
    std::vector<int64_t> class_ids;
    std::vector<std::array<int, 3>> pairs;
    uint64_t batch_index = 0;
    // Every pair: when the part has more rows than are compared, rows from all
    // over it (a part in class order would else give a few classes only).
    const bool every_pair = spec.pair_metrics && spec.every_pair;
    // The rows `take` of a batch, through the model.
    const auto add = [&](const Batch& batch, const std::vector<int32_t>& take) {
        const auto ids = RowClasses(batch.labels, batch.size);
        const Tensor output = forward(batch);
        const auto& shape = output.Shape();
        if (shape.size() != 2 || shape[0] != batch.size) {
            throw std::runtime_error("metric evaluation needs [N, D] embeddings from the encoder");
        }
        const size_t offset = class_ids.size();
        kept.push_back(take.size() == batch.size ? output : RowsAt(output, take));
        for (const int32_t row : take) class_ids.push_back(ids[static_cast<size_t>(row)]);
        // The rows of a batch taken without spreading are its first ones.
        if (spec.pair_metrics && !every_pair) {
            for (const auto& p : SelectBatchPairs(ids, spec.pair_seed, batch_index)) {
                if (static_cast<size_t>(p[0]) < take.size() && static_cast<size_t>(p[1]) < take.size()) {
                    pairs.push_back({static_cast<int>(offset) + p[0], static_cast<int>(offset) + p[1], p[2]});
                }
            }
        }
        ++batch_index;
    };

    rows.Reset();
    const size_t total = every_pair ? rows.GetNumSamples() : 0;
    bool truncated = total > spec.max_rows;
    // Items reached by number: only the compared ones are prepared and run.
    std::optional<std::vector<size_t>> items;
    if (truncated) items = rows.PhaseItems();
    if (items) {
        std::vector<size_t> chosen;
        for (size_t i = 0; i < items->size(); ++i)
            if (SpreadRow(i, items->size(), spec.max_rows)) chosen.push_back((*items)[i]);
        const size_t batches = (std::max<size_t>)(rows.GetNumBatches(), 1);
        const size_t at_a_time = std::clamp<size_t>((total + batches - 1) / batches, 1, kItemsAtATime);
        ForItems(rows, chosen, at_a_time, [&](const Batch& batch) {
            if (stopped && stopped()) return false;
            std::vector<int32_t> all(batch.size);
            std::iota(all.begin(), all.end(), 0);
            add(batch, all);
            return true;
        });
    } else {
        size_t seen = 0;
        while (!rows.IsEpochComplete() && class_ids.size() < spec.max_rows) {
            if (stopped && stopped()) break;
            const Batch batch = rows.GetNextBatch();
            if (!batch.IsValid()) break;
            std::vector<int32_t> take;
            for (size_t i = 0; i < batch.size && class_ids.size() + take.size() < spec.max_rows; ++i)
                if (!every_pair || SpreadRow(seen + i, total, spec.max_rows)) take.push_back(static_cast<int32_t>(i));
            seen += batch.size;
            truncated = truncated || take.size() < batch.size;
            if (!take.empty()) add(batch, take);
        }
        truncated = truncated || (class_ids.size() >= spec.max_rows && !rows.IsEpochComplete());
    }
    rows.Reset();
    if (truncated) {
        spdlog::warn("Metric evaluation used {} rows of the partition{} (the evaluation cap)", class_ids.size(),
                     every_pair ? ", spread evenly over it" : ", the first ones");
    }

    MetricEvaluation result = EvaluateMetricEmbeddings(kept.size() == 1 ? kept.front() : kept.empty() ? Tensor() : Tensor::Cat(kept, 0),
                                                       std::move(class_ids), pairs, spec);
    result.truncated = truncated;
    return result;
}

}  // namespace cyxwiz
