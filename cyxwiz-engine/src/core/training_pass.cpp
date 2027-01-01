#include "training_pass.h"
#include "prefetch_batcher.h"

#include "classification_decision.h"
#include "label_policy.h"
#include "loss_node_types.h"
#include "matching_pairs.h"
#include "run_measure.h"
#include "model_builder.h"
#include "noise_removal.h"
#include "paired_speech_text.h"
#include "sequence_length_readers.h"
#include "spatial_batch_layout.h"
#include "spatial_sequential_head.h"
#include "training_trace_collector.h"

#include <arrayfire.h>
#include <cyxwiz/losses/classification.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace cyxwiz {

StepKind StepKindOf(const LabelPolicy& policy) {
    if (policy.mode == LabelMode::SequenceTags) return StepKind::Tags;
    if (policy.mode == LabelMode::CausalLM) return StepKind::NextToken;
    throw std::runtime_error("TrainingExecutor: token batches need a token tagging or causal LM label policy");
}

TrainingPassBatches::TrainingPassBatches(IBatcher& batcher, const LabelPolicy& tokens)
    : batcher_(&batcher), kind_(StepKindOf(tokens)), ignore_index_(tokens.ignore_index) {}

TrainingPassBatches::TrainingPassBatches(IBatcher& batcher, const TrainingConfiguration& config)
    : TrainingPassBatches(config) {
    batcher_ = &batcher;
}

TrainingPassBatches::TrainingPassBatches(const TrainingConfiguration& config) {
    const std::vector<CompiledLoss> losses = RunLosses(config);
    reads_.assign(losses.size(), TargetRead{});
    if (!config.HasFields()) {
        for (size_t i = 0; i < losses.size(); ++i) {
            reads_[i].data = AnswerShapeOf(config, i);
            if (reads_[i].data == AnswerShape::Pictures) picture_shape_ = config.input_shape;
        }
        return;
    }
    for (size_t i = 0; i < losses.size(); ++i) {
        reads_[i].part = losses[i].target_part;
        reads_[i].data = AnswerShapeOf(config, i);
        reads_[i].whole = AnswersWithRows(config, losses[i]);
        reads_[i].float_targets = losses[i].continuous;
        reads_[i].log1p_targets = losses[i].continuous && LossTargetsLog1p(losses[i].params);
        reads_[i].items = LossComparesPairs(losses[i].type);
        reads_[i].made = losses[i].target_made_by;
    }
}

TrainingStepInput TrainingStepInput::ForLoss(size_t loss) const {
    if (loss == 0) {
        TrainingStepInput first = *this;
        first.more_targets.clear();
        return first;
    }
    if (loss > more_targets.size()) throw std::out_of_range("the step has no targets for loss " + std::to_string(loss));
    TrainingStepInput step = *this;
    step.more_targets.clear();
    step.targets = more_targets[loss - 1].targets;
    step.target_lengths = more_targets[loss - 1].lengths;
    return step;
}

const Tensor* TrainingPassBatches::AsLossReads(const Tensor& values, TargetRead& read) {
    // A regression loss reads Float32: an integer target is cast on the
    // device, once per batch, and log(1 + target) taken in the same pass
    // when the loss asks for it. A classification loss takes the integer
    // ids as they are, as it takes a class label's.
    const DataType type = values.GetDataType();
    if (read.log1p_targets || (read.float_targets && type != DataType::Float32 && type != DataType::Float64)) {
        af::array cast = af::flat(values.GetRowMajorFlatArray()).as(f32);
        if (read.log1p_targets) cast = af::log1p(cast);
        read.cast = Tensor::FromRowMajorFlatArray(cast, values.Shape());
        return &read.cast;
    }
    return &values;
}

void TrainingPassBatches::LayOutPictures(const Batch& batch, TrainingStepInput& step) {
    if (picture_shape_.empty()) return;
    pictures_ = SpatialBatchFromRows(batch.data, picture_shape_);
    step.pictures = &pictures_;
}

const Tensor* TrainingPassBatches::ReadTargets(const Batch& batch, TargetRead& read,
                                               std::shared_ptr<const SequenceLengths>& lengths) const {
    lengths = nullptr;
    // The batch's own rows; pictures as one row of numbers where the model
    // gives them so.
    const auto as_the_model_gives = [&read](const Tensor& rows) {
        const std::vector<size_t>& shape = rows.Shape();
        if (read.data != AnswerShape::Flat || shape.size() < 3) return &rows;
        read.cast = rows.Reshape({shape.front(), rows.NumElements() / shape.front()});
        return static_cast<const Tensor*>(&read.cast);
    };
    if (!read.part && read.data != AnswerShape::None)
        return read.data == AnswerShape::Pictures ? &pictures_ : as_the_model_gives(batch.data);
    // A target made inside the model (251.16a): one count per character, 0
    // on the padded ones, so its lengths are the text's. Its values come
    // after the forward (ReadMadeTargets).
    if (read.made) {
        const BatchField* text = batch.FindField(read.made.lengths_part);
        if (!text || !text->HasLengths()) {
            throw std::runtime_error("the loss's targets are made by the model, one per character, and the batch has "
                                     "no " + read.made.lengths_part + " part with its lengths (the batch has " +
                                     BatchShapesText(batch) + ")");
        }
        lengths = std::make_shared<const SequenceLengths>(text->lengths, text->values.Shape().at(1));
        return nullptr;
    }
    if (!read.part) return &batch.labels;
    // The part bound to the loss's targets, found by its compiled name.
    const BatchField* part = batch.FindField(*read.part);
    if (!part) {
        throw std::runtime_error(
            read.part->empty()
                ? "the batch has named parts (" + BatchShapesText(batch) + "), and none is the loss's targets"
                : "the batch has no '" + *read.part + "' part, which the loss's targets read (the batch has " +
                      BatchShapesText(batch) + ")");
    }
    if (read.items && part->HasItems()) return &part->items;
    // A padded part's lengths, one object for the step's loss forward and
    // backward and its metrics (the mask made once, on the device).
    lengths = part->HasLengths() && !read.whole ? std::make_shared<const SequenceLengths>(part->lengths, part->values.Shape().at(1))
                                 : nullptr;
    return as_the_model_gives(*AsLossReads(part->values, read));
}

void TrainingPassBatches::ReadMadeTargets(const IExecutableModel& model, TrainingStepInput& step) {
    for (size_t i = 0; i < reads_.size(); ++i) {
        TargetRead& read = reads_[i];
        if (!read.made) continue;
        read.made_value = model.OutputOf(read.made.node_id, read.made.pin_id);
        const Tensor* targets = AsLossReads(read.made_value, read);
        if (i == 0) {
            step.targets = targets;
        } else if (i - 1 < step.more_targets.size()) {
            step.more_targets[i - 1].targets = targets;
        } else {
            throw std::out_of_range("the step has no targets for loss " + std::to_string(i));
        }
    }
}

TrainingStepInput TrainingPassBatches::SampleStep(const Batch& batch, const TrainingConfiguration& config,
                                                   Tensor& storage) {
    TrainingPassBatches binding(config);
    TrainingStepInput step;
    step.batch = &batch;
    step.size = batch.size;
    step.last = true;
    auto& read = binding.reads_.at(0);
    if (read.data == AnswerShape::Pictures) {
        binding.LayOutPictures(batch, step);
        storage = std::move(binding.pictures_);
        step.pictures = step.targets = &storage;
        return step;
    }
    step.targets = binding.ReadTargets(batch, read, step.target_lengths);
    if (step.targets == &read.cast) {
        storage = std::move(read.cast);
        step.targets = &storage;
    }
    return step;
}

void TrainingPassBatches::ResolveSampleTarget(const IExecutableModel& model, const TrainingConfiguration& config,
                                               TrainingStepInput& step, Tensor& storage) {
    if (step.targets) return;
    TrainingPassBatches binding(config);
    binding.reads_.resize(1);  // Debug samples evaluate only the primary loss.
    binding.ReadMadeTargets(model, step);
    if (!step.targets) throw std::runtime_error("The debug sample has no primary target after forward");
    auto& read = binding.reads_.front();
    storage = step.targets == &read.cast ? std::move(read.cast) : std::move(read.made_value);
    step.targets = &storage;
}

bool TrainingPassBatches::Next(TrainingStepInput& step) {
    step = TrainingStepInput{};
    batch_ = batcher_->GetNextBatch();
    if (!batch_.IsValid()) return false;
    if (kind_ != StepKind::Rows && batch_.labels.NumElements() == 0) {
        throw std::runtime_error("TrainingExecutor: the token batch has no targets (tags or next tokens)");
    }
    step.batch = &batch_;
    step.kind = kind_;
    LayOutPictures(batch_, step);
    step.targets = ReadTargets(batch_, reads_.front(), step.target_lengths);
    for (size_t i = 1; i < reads_.size(); ++i) {
        TrainingStepInput::LossTarget target;
        target.targets = ReadTargets(batch_, reads_[i], target.lengths);
        step.more_targets.push_back(std::move(target));
    }
    step.ignore_index = ignore_index_;
    step.size = batch_.size;
    step.last = batch_.last;
    return true;
}

LossAggregationWeightValue ResolveLossAggregationWeight(const Loss& loss, size_t observation_count) {
    switch (loss.GetReduction()) {
        case Reduction::Mean:
            return {static_cast<float>(observation_count), loss.GetLastMeanReductionDenominator()};
        case Reduction::Sum:
            return {1.0f, nullptr};
        case Reduction::None:
            throw std::runtime_error("TrainingExecutor requires a scalar loss reduction");
    }
    throw std::runtime_error("TrainingExecutor received an unknown loss reduction");
}

LossAggregationWeightValue StepLossWeight(const Loss& loss, const TrainingStepInput& step) {
    if (step.Rows()) return ResolveLossAggregationWeight(loss, step.size);
    LossAggregationWeightValue weight = ResolveLossAggregationWeight(loss, 0);
    if (weight.device == nullptr && loss.GetReduction() == Reduction::Mean)
        weight.host = static_cast<float>(CountValidTargetTokens(*step.targets, step.ignore_index));
    return weight;
}

// The batcher builds sequence targets on the host, so this needs no device
// round trip.
size_t CountValidTargetTokens(const Tensor& targets, int64_t ignore_index) {
    size_t valid = 0;
    const size_t count = targets.NumElements();
    if (targets.GetDataType() == DataType::Int64) {
        const int64_t* ids = targets.ReadData<int64_t>();
        for (size_t i = 0; i < count; ++i) valid += ids[i] != ignore_index ? 1 : 0;
    } else if (targets.GetDataType() == DataType::Int32) {
        const int32_t* ids = targets.ReadData<int32_t>();
        for (size_t i = 0; i < count; ++i) valid += static_cast<int64_t>(ids[i]) != ignore_index ? 1 : 0;
    } else if (targets.GetDataType() == DataType::Float32) {
        const float* ids = targets.ReadData<float>();
        for (size_t i = 0; i < count; ++i) {
            // INT64_MAX rounds up to 2^63 in Float32. The upper bound is exclusive.
            const float id = ids[i];
            if (!std::isfinite(id) || id < -0x1p63f || id >= 0x1p63f || std::trunc(id) != id)
                throw std::invalid_argument("Token targets must be finite integer IDs in the Int64 range");
            valid += static_cast<int64_t>(id) != ignore_index ? 1 : 0;
        }
    } else {
        throw std::invalid_argument("Token targets require Int32, Int64 or integral Float32 IDs");
    }
    return valid;
}

std::optional<int> ClassificationMetricIgnoreIndex(const TrainingConfiguration& config) {
    // The run's one value, read alone: resolving the whole loss here worked
    // out its class weights too, without the run's label policy.
    if (config.loss_type != gui::NodeType::CrossEntropyLoss && config.loss_type != gui::NodeType::NLLLoss &&
        config.loss_type != gui::NodeType::PreferencePairLoss)
        return std::nullopt;
    return RunIgnoreIndex(config);
}

Tensor ForwardRows(IExecutableModel& model, const TrainingConfiguration& config, const Batch& batch) {
    // A source with named parts: each part on its own pin (TOFIX251 251.13).
    if (batch.HasFields()) return model.ForwardFields(batch);
    if (!batch.HasSparseFeatures()) {
        // Batchers hand out batch-first rows, prefetch included; the layout
        // change happens here, on the thread that runs the model.
        return UsesSpatialSequentialInput(config) ? model.Forward(SpatialBatchFromRows(batch.data, config.input_shape))
                                                  : model.Forward(batch.data);
    }
    if (!model.SupportsSparseCsrInput()) {
        throw std::runtime_error("TrainingExecutor received sparse features for a model without a Linear first projection");
    }
    const auto sparse_view = batch.sparse_features->View();
    Tensor predictions = model.ForwardSparseCsr(sparse_view);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Forward", "rows=" + std::to_string(sparse_view.rows) + " features=" +
                                             std::to_string(sparse_view.columns) +
                                             " nnz=" + std::to_string(sparse_view.nnz));
    return predictions;
}

Tensor ForwardStep(IExecutableModel& model, const TrainingConfiguration& config, const TrainingStepInput& step) {
    // A padded batch's lengths to the layers that read them, for this forward
    // only (TOFIX242 2.5f): one device tensor; the masks are made on the device.
    // A batch without lengths gives none (not counted from its ids, 2.5i).
    // A batch with named parts (TOFIX251 251.13): each padded input part's own
    // lengths to the modules routed to it, the part found by its compiled
    // name; a part the batch gives no lengths gives none. A Length
    // Regulator's frames part too (TOFIX251 251.16), a loss's target only.
    if (model.ReadsSequenceLengths()) {
        if (step.batch->HasFields()) {
            for (size_t f = 0; f < config.fields.size(); ++f) {
                if (!IsLengthsField(config, f)) continue;
                const BatchField* field = step.batch->FindField(config.fields[f].name);
                model.SetSequenceLengths(f, field && field->HasLengths()
                                                ? std::make_shared<const SequenceLengths>(
                                                      field->lengths, field->values.Shape().at(1))
                                                : nullptr);
            }
        } else {
            model.SetSequenceLengths(step.batch->HasLengths()
                                         ? std::make_shared<const SequenceLengths>(step.batch->lengths,
                                                                                   step.batch->data.Shape().at(1))
                                         : nullptr);
        }
    }
    if (step.pictures) return model.Forward(*step.pictures);
    if (step.Rows()) return ForwardRows(model, config, *step.batch);
    return model.Forward(step.batch->data);
}

Tensor ForwardEmbeddings(IExecutableModel& model, const TrainingConfiguration& config, const Batch& batch) {
    TrainingStepInput step;
    step.batch = &batch;
    step.size = batch.size;
    struct WholeModelAgain {
        IExecutableModel& model;
        ~WholeModelAgain() { model.StopAfterNode(std::nullopt); }
    } whole_again{model};
    if (config.embedding_node_id >= 0) model.StopAfterNode(config.embedding_node_id);
    return ForwardStep(model, config, step);
}

Tensor RowErrors(const TrainingStepInput& step, const Tensor& given) {
    const size_t rows = step.batch->size, width = rows > 0 ? given.NumElements() / rows : 0;
    const auto count = static_cast<dim_t>(rows), size = static_cast<dim_t>(width);
    const af::array difference = given.GetSemanticArray().as(f32) - step.targets->GetSemanticArray().as(f32);
    // Pictures as the model runs on them have their rows last.
    const af::array errors =
        step.pictures && step.targets == step.pictures
            ? af::flat(af::sqrt(af::mean(af::moddims(difference * difference, size, count), 0)))
            : af::flat(af::sqrt(af::mean(af::moddims(difference * difference, count, size), 1)));
    return Tensor::FromRowMajorFlatArray(errors, {rows});
}

void GiveLossTargetLengths(Loss& loss, const TrainingStepInput& step) {
    if (auto* reader = dynamic_cast<SequenceLengthReader*>(&loss)) {
        reader->SetSequenceLengths(step.target_lengths);
    } else if (step.target_lengths) {
        throw std::runtime_error("'" + loss.GetName() +
                                 "' reads every position of its targets, and the targets are padded after each "
                                 "row's steps. Losses that read each row's length: MSE, L1, Smooth L1 and Huber Loss, "
                                 "and on sounds SI-SDR and Multi-Resolution STFT Loss");
    }
}

namespace {

// The step's targets as the loss reads them: a padded [B, T] target against a
// [B, T, 1] prediction seen as [B, T, 1] (`viewed` holds it); else the
// targets as they are.
const Tensor& LossTargets(const Tensor& predictions, const TrainingStepInput& step, Tensor& viewed) {
    // A target made inside the model comes after the forward (251.16a).
    if (!step.targets)
        throw std::runtime_error("the loss's targets are made by the model, and the step read none after its forward");
    const Tensor& targets = *step.targets;
    if (!step.target_lengths) return targets;
    const auto& shape = predictions.Shape();
    const auto& target_shape = targets.Shape();
    if (shape.size() != target_shape.size() + 1 || shape.back() != 1 ||
        !std::equal(target_shape.begin(), target_shape.end(), shape.begin()))
        return targets;
    viewed = targets.Reshape(shape);
    return viewed;
}

}  // namespace

Tensor StepLossForward(Loss& loss, const Tensor& predictions, const TrainingStepInput& step) {
    GiveLossTargetLengths(loss, step);
    Tensor viewed;
    return loss.Forward(predictions, LossTargets(predictions, step, viewed));
}

Tensor StepLossGradient(Loss& loss, const Tensor& predictions, const TrainingStepInput& step, float weight) {
    GiveLossTargetLengths(loss, step);
    Tensor viewed;
    Tensor grad = loss.Backward(predictions, LossTargets(predictions, step, viewed));
    // ArrayFire can flatten trailing-1 dimensions (e.g. [16,1] -> [16]):
    // the model's shape back, without a host copy.
    if (grad.Shape() != predictions.Shape() && grad.NumElements() == predictions.NumElements()) {
        grad = grad.Reshape(predictions.Shape());
    }
    // The loss's weight in the total (TOFIX251 251.15): one multiply on the
    // device, none at 1.
    if (weight != 1.0f) grad = grad * weight;
    return grad;
}

void BackwardStep(IExecutableModel& model, Loss& loss, const Tensor& predictions, const TrainingStepInput& step,
                  float weight) {
    Tensor grad = StepLossGradient(loss, predictions, step, weight);
    if (model.History()) model.History()->LossReturn(0, grad);
    if (!step.batch->HasSparseFeatures()) {
        model.Backward(grad);
        return;
    }
    if (!model.SupportsSparseCsrInput()) {
        throw std::runtime_error(
            "TrainingExecutor cannot backpropagate sparse features through a model without a Linear first projection");
    }
    const auto sparse_view = step.batch->sparse_features->View();
    model.BackwardSparseCsr(sparse_view, grad);
    TrainingTraceCollector::Instance().RecordRuntimeEvent(
        "SparseFirstProjection.Backward", "rows=" + std::to_string(sparse_view.rows) + " features=" +
                                              std::to_string(sparse_view.columns) +
                                              " nnz=" + std::to_string(sparse_view.nnz) +
                                              " input_gradient=not_materialized");
}

void RethrowNamingBatch(const std::string& where, const Batch& batch) {
    try {
        throw;
    } catch (const BatchStepError&) {
        throw;
    } catch (const std::exception& error) {
        throw BatchStepError(where + " (" + BatchShapesText(batch) + "): " + error.what());
    }
}

OptimizerStepSettings OptimizerStepSettingsFor(const TrainingConfiguration& config) {
    OptimizerStepSettings settings;
    settings.regularization_l1 = config.regularization_l1;
    settings.regularization_l2 = config.regularization_l2;
    settings.grad_clip_norm = config.grad_clip_norm;
    return settings;
}

PassMetrics::PassMetrics(const TrainingConfiguration& config, const std::vector<std::string>& tag_labels,
                         bool sequences)
    : config_(config),
      tag_labels_(tag_labels),
      sequences_(sequences),
      regression_(!sequences && UsesContinuousTargetMetrics(config)),
      time_to_event_(!sequences && UsesTimeToEventTargets(config)),
      sound_(!sequences && UsesSoundTargets(config)),
      pairs_(!sequences && UsesPairTargets(config)),
      language_model_(sequences && config.sequence_batch.create_causal_lm_targets),
      ignore_index_(ClassificationMetricIgnoreIndex(config)) {}

std::optional<size_t> PassMetrics::Add(const TrainingStepInput& step, const Tensor& predictions, bool counts) {
    if (sound_ || pairs_) return std::nullopt;
    if (step.Rows()) {
        if (time_to_event_) {
            concordance.Add(predictions, *step.targets, step.batch ? step.batch->row_ids : std::vector<int64_t>{});
        } else if (regression_ && step.target_lengths) {
            // A padded target: only each row's real steps count (251.14).
            sums.AddMaskedRegression(predictions, *step.targets, *step.target_lengths);
        } else if (regression_) {
            Tensor values;
            sums.AddRegression(InTargetUnits(config_.loss_type, predictions, values), *step.targets, step.size, config_.output_size,
                               config_.regression_target_transform);
        } else {
            return sums.AddClassification(predictions, *step.targets, step.size, config_.output_size,
                                          ClassificationDecisionModeForLoss(config_.loss_type, config_.metric_mining),
                                          ignore_index_, config_.pair_decision_threshold);
        }
    } else if (step.kind == StepKind::NextToken) {
        language_model_ = true;
        if (counts) sums.AddCounts(NextTokenAccuracyCountsOnDevice(predictions, *step.targets, step.ignore_index));
    } else {
        AccumulateSequenceTagMetrics(
            tags, ComputeSequenceTagMetricsFromLogits(predictions, *step.targets, tag_labels_, step.ignore_index));
    }
    return std::nullopt;
}

void PassMetrics::Restore(const MetricAccumulator::Totals& saved, const SequenceTagMetrics& saved_tags) {
    sums.Restore(saved);
    tags = saved_tags;
}

void PassMetrics::Read(std::string_view sums_operation, std::string_view counts_operation) {
    totals = sums.Read(sums_operation, counts_operation);
    if (language_model_) {
        tags.correct_tokens = totals.correct;
        tags.total_tokens = totals.total;
    }
}

PassConcordance ReadPassConcordance(const PassMetrics& metrics, const TrainingConfiguration& config,
                                    const IBatcher* batcher, std::string_view operation, const std::string& where) {
    ConcordanceCollector::Rows rows = metrics.concordance.Read(operation);
    const std::vector<std::string> columns = TrainingTargetColumns(config, TrainingLabelColumn(config, ""));
    const std::string time_column = columns.empty() ? std::string() : columns.front();
    if (std::string problem = TimeToEventRowsProblem(rows, time_column, config.target.event_column, where);
        !problem.empty()) {
        throw std::runtime_error(problem);
    }
    ReadTimesInFloat64(rows, batcher, time_column);
    PassConcordance out = ScorePassConcordance(rows, batcher, ConcordanceStrataColumn(config.loss_params));
    out.risks = std::move(rows.risks);
    out.row_ids = std::move(rows.row_ids);
    return out;
}

RunMeasureValue MeasureValueOf(const PassConcordance& concordance) {
    RunMeasureValue out;
    out.value = concordance.result.index;
    out.text = DescribeConcordance(concordance.result);
    out.note = concordance.note;
    out.log_extra = ", batches without an event=" + std::to_string(concordance.batches_without_event) + " of " +
                    std::to_string(concordance.batches);
    const auto count = [&out](const char* key, size_t value) {
        RunMeasureFigure figure;
        figure.key = key;
        figure.value = static_cast<double>(value);
        out.figures.push_back(std::move(figure));
    };
    count("batches", concordance.batches);
    count("batches_without_event", concordance.batches_without_event);
    if (concordance.result.stratified) {
        count("strata", concordance.result.strata.size());
        out.qualifier = "mean of " + std::to_string(concordance.result.strata.size()) + " strata";
    }
    return out;
}

namespace {

// Which of the kept rows are the same item is the loss's Same item part, read by
// the rows' numbers in the data, as the strata of a C-index are.
RunMeasureValue ReadPairRecall(PairRecallCollector& pairs, const TrainingConfiguration& config,
                               const IBatcher* batcher) {
    const std::vector<int64_t>& rows = pairs.RowIds();
    std::vector<int32_t> items;
    std::string error = "the rows have no numbers in their data", note;
    if (!batcher || rows.size() != pairs.KeptRows() ||
        !batcher->ItemNumbersAtRows(RunLosses(config).front().target_part, rows, items, error)) {
        items.resize(pairs.KeptRows());
        std::iota(items.begin(), items.end(), 0);
        note = "Each row counts as an item of its own (" + error + ").";
    }
    return pairs.Value(items, PairSideNames(config.graph_plan), std::move(note));
}

}  // namespace

std::optional<RunMeasureValue> ReadPassMeasure(const ObjectivePass& pass, const TrainingConfiguration& config,
                                               const IBatcher* batcher, std::string_view operation,
                                               const std::string& where) {
    const std::shared_ptr<const RunMeasure> measure = RunMeasureOf(config);
    if (!measure) return std::nullopt;
    if (measure->key == kCIndexKey)
        return MeasureValueOf(ReadPassConcordance(pass.Part(0), config, batcher, operation, where));
    if (measure->key == kSiSdrGainKey && pass.Gain()) return pass.Gain()->Value(operation);
    // Not of the pass's predictions: a pass of its own up to the compared
    // layer (EvaluateMetricLearning).
    if (measure->key == kEqualErrorRateKey) return std::nullopt;
    if (measure->key == kMeanRecallKey && pass.Pairs()) {
        if (pass.Pairs()->Rows() == 0) return std::nullopt;  // a training pass keeps none
        return ReadPairRecall(*pass.Pairs(), config, batcher);
    }
    throw std::runtime_error("the run's measure '" + measure->key + "' is not read from its passes");
}

float PassMetrics::Accuracy() {
    if (time_to_event_ || sound_ || pairs_) return kNoAccuracy;
    if (!sequences_) return static_cast<float>(totals.Accuracy());
    FinalizeSequenceTagMetricRates(tags);
    return static_cast<float>(tags.token_accuracy);
}

float PassMetrics::EntityF1() {
    FinalizeSequenceTagMetricRates(tags);
    return static_cast<float>(tags.entity_f1);
}

Tensor AddStepLoss(Loss& loss, const Tensor& predictions, const TrainingStepInput& step, PassMetrics& metrics,
                   bool counts) {
    Tensor batch_loss = StepLossForward(loss, predictions, step);
    // The weight after the loss: a Mean loss's denominator is its last forward's.
    metrics.AddLoss(batch_loss, StepLossWeight(loss, step));
    metrics.Add(step, predictions, counts);
    return batch_loss;
}

Tensor EvaluateStep(IExecutableModel& model, Loss& loss, const TrainingConfiguration& config,
                    const TrainingStepInput& step, PassMetrics& metrics) {
    Tensor predictions = ForwardStep(model, config, step);
    AddStepLoss(loss, predictions, step, metrics, true);
    return predictions;
}

TrainingConfiguration LossView(const TrainingConfiguration& config, const CompiledLoss& loss) {
    TrainingConfiguration view = config;
    view.loss_type = loss.type;
    view.loss_params = loss.params;
    view.loss_node_id = loss.node_id;
    view.loss_extension_type_id = loss.extension_type_id;
    view.loss_extension_version = loss.extension_version;
    view.loss_extension_name = loss.extension_name;
    if (loss.output_size > 0) view.output_size = loss.output_size;
    view.target.value_kind = loss.target_part == kCleanPart ? TargetValueKind::Sound
                             : LossComparesPairs(loss.type) ? TargetValueKind::Pairs
                             : loss.continuous              ? TargetValueKind::Continuous
                                                            : TargetValueKind::Categorical;
    // The labels' inverse transform is the labels' own: a part's target has
    // none, nor has one the model makes (251.16a).
    if (!loss.target_part.empty() || loss.target_made_by) view.regression_target_transform = RegressionTargetTransform{};
    view.losses = {loss};
    return view;
}

RunObjective::RunObjective(const TrainingConfiguration& config, Loss& first, const LabelPolicy* labels)
    : config_(config), compiled_(RunLosses(config)) {
    // Compile refuses this; a configuration made in code is checked here.
    if (compiled_.size() > 1 && config.grad_accum_steps > 1)
        throw std::runtime_error("gradient accumulation sums batches by one loss's count, and this run trains " +
                                 std::to_string(compiled_.size()) + " losses: set grad_accum_steps to 1");
    views_.resize(compiled_.size());
    owned_.resize(compiled_.size());
    losses_.assign(compiled_.size(), &first);
    for (size_t i = 1; i < compiled_.size(); ++i) {
        views_[i] = std::make_unique<TrainingConfiguration>(LossView(config, compiled_[i]));
        owned_[i] = BuildLossFromConfig(*views_[i], labels);
        if (!owned_[i]) {
            throw std::runtime_error("the loss '" + compiled_[i].label + "' could not be built");
        }
        losses_[i] = owned_[i].get();
    }
}

std::vector<Tensor> RunObjective::Predictions(IExecutableModel& model, Tensor first) const {
    std::vector<Tensor> predictions;
    predictions.reserve(Count());
    predictions.push_back(std::move(first));
    for (size_t i = 1; i < Count(); ++i) predictions.push_back(model.Prediction(i));
    return predictions;
}

void RunObjective::Backward(IExecutableModel& model, const std::vector<Tensor>& predictions,
                            const TrainingStepInput& step) const {
    if (Count() == 1) {
        BackwardStep(model, LossAt(0), predictions.front(), step, compiled_.front().weight);
        return;
    }
    if (step.batch->HasSparseFeatures()) {
        throw std::runtime_error("a graph with several losses reads dense rows; this batch has sparse features");
    }
    std::vector<Tensor> gradients;
    gradients.reserve(Count());
    for (size_t i = 0; i < Count(); ++i) {
        gradients.push_back(StepLossGradient(LossAt(i), predictions[i], step.ForLoss(i), compiled_[i].weight));
        if (model.History()) model.History()->LossReturn(i, gradients.back());
    }
    model.BackwardHeads(gradients);
}

ObjectivePass::ObjectivePass(const RunObjective& objective, const std::vector<std::string>& tag_labels,
                             bool sequences)
    : objective_(objective) {
    parts_.reserve(objective.Count());
    for (size_t i = 0; i < objective.Count(); ++i)
        parts_.push_back(std::make_unique<PassMetrics>(objective.ViewOf(i), tag_labels, sequences));
    if (UsesSoundTargets(objective.ViewOf(0))) gain_ = std::make_unique<SoundGain>(objective.ViewOf(0));
    if (UsesPairTargets(objective.ViewOf(0))) pairs_ = std::make_unique<PairRecallCollector>();
}

std::vector<Tensor> ObjectivePass::Forward(const std::vector<Tensor>& predictions,
                                           const TrainingStepInput& step) const {
    std::vector<Tensor> losses;
    losses.reserve(parts_.size());
    if (parts_.size() == 1) {
        losses.push_back(StepLossForward(objective_.LossAt(0), predictions.front(), step));
        return losses;
    }
    for (size_t i = 0; i < parts_.size(); ++i)
        losses.push_back(StepLossForward(objective_.LossAt(i), predictions[i], step.ForLoss(i)));
    return losses;
}

LossAggregationWeightValue ObjectivePass::Add(const std::vector<Tensor>& batch_losses,
                                              const std::vector<Tensor>& predictions, const TrainingStepInput& step,
                                              bool counts) {
    if (gain_) gain_->Add(predictions.front(), *step.batch);
    // The weight after the loss: a Mean loss's denominator is its last forward's.
    if (parts_.size() == 1) {
        const auto& loss = objective_.LossAt(0);
        auto weight = StepLossWeight(loss, step);
        auto& part = *parts_.front();
        const auto valid = part.Add(step, predictions.front(), counts);
        // Only plain index CE with the very same ignore policy uses the
        // accuracy denominator. A caller can supply its own first loss.
        if (valid && weight.device) {
            const auto* ce = dynamic_cast<const CrossEntropyLoss*>(&loss);
            if (ce && ce->GetClassWeights().empty() && ce->GetLabelSmoothing() == 0.f &&
                part.UsesIgnoreIndex(ce->GetIgnoreIndex())) {
                const float rows = static_cast<float>(*valid);
                // Preserve the loss tensor for mixed-residency windows.
                if (objective_.ViewOf(0).grad_accum_steps > 1) {
                    weight.host = rows;
                    weight.known_on_host = true;
                }
                // Empty means still need the device's 0/0 guard.
                if (*valid != 0) {
                    part.AddLoss(batch_losses.front(), {rows, nullptr});
                    return weight;
                }
            }
        }
        part.AddLoss(batch_losses.front(), weight);
        return weight;
    }
    LossAggregationWeightValue first;
    for (size_t i = 0; i < parts_.size(); ++i) {
        const TrainingStepInput loss_step = step.ForLoss(i);
        const LossAggregationWeightValue weight = StepLossWeight(objective_.LossAt(i), loss_step);
        parts_[i]->AddLoss(batch_losses[i], weight);
        parts_[i]->Add(loss_step, predictions[i], counts);
        if (i == 0) first = weight;
    }
    return first;
}

std::vector<Tensor> ObjectivePass::AddStep(const std::vector<Tensor>& predictions, const TrainingStepInput& step,
                                           bool counts) {
    std::vector<Tensor> losses = Forward(predictions, step);
    Add(losses, predictions, step, counts);
    return losses;
}

void ObjectivePass::Read(std::string_view sums_operation, std::string_view counts_operation) {
    for (auto& part : parts_) part->Read(sums_operation, counts_operation);
}

float ObjectivePass::Loss(size_t i) const { return parts_[i]->Loss(objective_.LossAt(i).GetReduction()); }

float ObjectivePass::Total() const {
    // On the host after Read: each loss over its own real elements, times
    // its weight (design section 17), not a mean of the batches' totals.
    float total = 0.0f;
    for (size_t i = 0; i < parts_.size(); ++i) {
        const float weight = objective_.At(i).weight;
        const float weighted = weight == 1.0f ? Loss(i) : weight * Loss(i);
        total = i == 0 ? weighted : total + weighted;
    }
    return total;
}

std::string ObjectivePass::NonFiniteWords(std::string_view one_loss) const {
    for (size_t i = 0; i < parts_.size(); ++i) {
        if (parts_[i]->totals.finite) continue;
        const std::string loss =
            parts_.size() == 1 ? std::string(one_loss) : "the '" + objective_.At(i).label + "' loss";
        if (!std::isfinite(parts_[i]->totals.weight_sum))
            return loss + " has a non-finite sum of loss weights";
        return loss + " became " + (std::isnan(parts_[i]->totals.loss_sum) ? "NaN" : "infinite");
    }
    return {};
}

Tensor ObjectivePass::BatchTotal(const std::vector<Tensor>& batch_losses) const {
    Tensor total;
    for (size_t i = 0; i < batch_losses.size(); ++i) {
        const float weight = objective_.At(i).weight;
        Tensor weighted = weight == 1.0f ? batch_losses[i] : batch_losses[i] * weight;
        total = i == 0 ? std::move(weighted) : total + weighted;
    }
    return total;
}

void TrainingPassBatches::TracePrefix(size_t rows) {
    if (!batcher_) return;
    if (auto* prefetch=dynamic_cast<PrefetchBatcher*>(batcher_)) prefetch->TraceSourcePrefix(rows);
    else batcher_->TracePrefix(rows);
}

std::vector<Tensor> EvaluateHeads(IExecutableModel& model, const TrainingConfiguration& config,
                                  TrainingPassBatches& batches, TrainingStepInput& step, ObjectivePass& pass) {
    std::vector<Tensor> heads;
    heads.reserve(pass.Count());
    heads.push_back(ForwardStep(model, config, step));
    batches.ReadMadeTargets(model, step);
    // The other heads of a graph with several losses (RunObjective::Predictions).
    for (size_t i = 1; i < pass.Count(); ++i) heads.push_back(model.Prediction(i));
    pass.AddStep(heads, step, true);
    // What an evaluation alone keeps: the rows the search over the whole part reads.
    if (PairRecallCollector* pairs = pass.Pairs()) pairs->Add(heads.front(), step.batch->row_ids);
    return heads;
}

Tensor EvaluateStep(IExecutableModel& model, const TrainingConfiguration& config, TrainingPassBatches& batches,
                    TrainingStepInput& step, ObjectivePass& pass) {
    auto heads=EvaluateHeads(model,config,batches,step,pass);
    return std::move(heads.front());
}

}  // namespace cyxwiz
