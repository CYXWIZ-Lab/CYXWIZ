#include "preference_step.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_host_values.h"  // DeviceHasDouble, DeviceError
#include "model_builder.h"
#include "sequence_batcher.h"

#include <algorithm>
#include <cmath>
#include <typeinfo>
#include "training_checkpoint.h"

#include <cyxwiz/losses/classification.h>
#include <cyxwiz/sequence_lengths.h>

#include <arrayfire.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

// A token window through a model, with the batch's lengths for the layers
// that read them (as ForwardStep hands them to the policy).
Tensor ForwardTokens(IExecutableModel& model, const Tensor& ids, const Tensor& lengths) {
    if (model.ReadsSequenceLengths())
        model.SetSequenceLengths(lengths.Shape().empty()
                                     ? nullptr
                                     : std::make_shared<const SequenceLengths>(lengths, ids.Shape().at(1)));
    return model.Forward(ids);
}

af::array SequenceSums(const Tensor& logits, const Tensor& targets, int ignore_index) {
    return af::flat(SequenceTargetLogProbSums(logits, targets, ignore_index).sums.GetSemanticArray());
}

}  // namespace

std::map<std::string, Tensor> DeepCopyTensors(const std::map<std::string, Tensor>& tensors) {
    std::map<std::string, Tensor> out;
    for (const auto& [name, tensor] : tensors) {
        if (tensor.NumElements() == 0) {
            out.emplace(name, tensor);
            continue;
        }
        af::array copy = tensor.GetRowMajorFlatArray().copy();
        copy.eval();
        out.emplace(name, Tensor::FromRowMajorFlatArray(copy, tensor.Shape()));
    }
    return out;
}

PreferenceScoreCache::PreferenceScoreCache(const TrainingConfiguration& config, IBatcher* reader,
                                           const IExecutableModel* reference, int epochs) {
    if (epochs < 2 || !reference || !reader || typeid(*reader) != typeid(SequenceBatcher) ||
        config.layers.empty()) return;
    // Stateful, custom and unknown layers always get fresh reference forwards.
    for (const auto& layer : config.layers) {
        switch (layer.type) {
            case gui::NodeType::Embedding:
            case gui::NodeType::TransformerDecoder:
            case gui::NodeType::LayerNorm:
            case gui::NodeType::TimeDistributed:
            case gui::NodeType::Dense:
            case gui::NodeType::PositionalEncoding:
                break;
            default:
                return;
        }
    }
    reader_ = static_cast<const SequenceBatcher*>(reader);
    reference_ = reference;
}

PreferenceScoreCache::Scores* PreferenceScoreCache::ForBatch(const IExecutableModel& reference,
                                                             const Batch& batch, int ignore_index) {
    if (!reader_ || reference_ != &reference) return nullptr;
    const auto indices = reader_->FixedTrainingPositions(batch.data.Shape()[0]);
    if (indices.empty()) return nullptr;
    const auto steps = batch.data.Shape()[1];
    const auto rejected = batch.paired_data.Shape()[1];
    if (auto found = entries_.find(indices.front()); found != entries_.end()) {
        auto& entry = found->second;
        if (entry.steps != steps || entry.rejected_steps != rejected || entry.ignore != ignore_index ||
            !std::equal(indices.begin(), indices.end(), entry.positions.begin(), entry.positions.end()))
            return nullptr;
        ++hits_;
        return &entry.scores;
    }
    // Cap both device allocation count and total payload (512 KiB of FP32 scores).
    constexpr size_t max_pairs = 65536;
    if (entries_.size() >= 512 || indices.size() > max_pairs - pairs_) return nullptr;
    pairs_ += indices.size();
    Entry entry{{indices.begin(), indices.end()}, steps, rejected, ignore_index, {}};
    return &entries_.emplace(indices.front(), std::move(entry)).first->second.scores;
}

PreferenceStepResult RunPreferenceBatch(IExecutableModel& policy, IExecutableModel& reference, const Batch& batch,
                                        float beta, int ignore_index, bool train,
                                        const std::function<void()>& before_chosen_forward,
                                        PreferenceScoreCache* cache) {
    if (!std::isfinite(beta) || beta <= 0.0f) throw std::invalid_argument("DPO beta must be finite and positive");
    if (!batch.HasPair()) throw std::runtime_error(kPreferencePairsMissing);
    if (batch.data.Shape().size() != 2 || batch.paired_data.Shape().size() != 2 ||
        batch.data.Shape()[0] != batch.paired_data.Shape()[0])
        throw std::runtime_error("Preference Loss (DPO): the chosen and rejected windows must be [pairs, tokens] "
                                 "with the same number of pairs");
    const size_t pairs = batch.data.Shape()[0];

    auto* saved = train && cache ? cache->ForBatch(reference, batch, ignore_index) : nullptr;
    std::optional<PreferenceScoreCache::Scores> fresh;
    auto& scores = saved ? *saved : fresh.emplace();
    if (scores.chosen.isempty()) {
        auto chosen = SequenceSums(ForwardTokens(reference, batch.data, batch.lengths), batch.labels, ignore_index);
        auto rejected = SequenceSums(ForwardTokens(reference, batch.paired_data, batch.paired_lengths),
                                     batch.paired_labels, ignore_index);
        scores = {std::move(chosen), std::move(rejected)};
    }

    // The policy's: chosen first, then rejected (the layers now hold the rejected forward).
    PreferenceStepResult result;
    result.pairs = pairs;
    if (before_chosen_forward) before_chosen_forward();
    result.chosen_logits = ForwardTokens(policy, batch.data, batch.lengths);
    const af::array pi_chosen = SequenceSums(result.chosen_logits, batch.labels, ignore_index);
    // A seeded replay supplies the same chosen logits for token metrics.
    // Release the first large output before allocating the rejected window.
    if (train && before_chosen_forward) result.chosen_logits = Tensor{};
    Tensor rejected_logits = ForwardTokens(policy, batch.paired_data, batch.paired_lengths);
    const af::array pi_rejected = SequenceSums(rejected_logits, batch.paired_labels, ignore_index);

    af::array margin = (pi_chosen - scores.chosen) - (pi_rejected - scores.rejected);
    margin.eval();
    const af::array z = margin * beta;
    // -log sigmoid(z), written so a large |z| does not overflow.
    const af::array per_pair = af::max(-z, 0.0) + af::log1p(af::exp(-af::abs(z)));
    af::array loss = af::mean(per_pair);
    loss.eval();
    result.margins = Tensor::FromSemanticArray(margin, {pairs});
    result.loss = Tensor::FromSemanticArray(loss.as(f32), {1});
    if (!train) return result;

    // d loss / d pi_rejected = +beta * (1 - sigmoid(z)) / pairs, and the
    // chosen half's is its negative. The scaled gradient is that times
    // d log-probability / d logits, so it is the loss's gradient as it is.
    af::array weight = af::sigmoid(-z) * (beta / static_cast<float>(pairs));
    weight.eval();
    const Tensor rejected_scale = Tensor::FromSemanticArray(weight, {pairs});
    const Tensor chosen_scale = Tensor::FromSemanticArray(-weight, {pairs});

    policy.Backward(ScaledTokenLogProbGradient(rejected_logits, batch.paired_labels, rejected_scale, ignore_index));
    rejected_logits = Tensor{};
    // The next backward replaces the layers' gradients: keep a copy of these.
    result.gradients = DeepCopyTensors(policy.GetGradients());

    // The chosen window again, so the layers hold its forward for its backward.
    if (before_chosen_forward) before_chosen_forward();
    Tensor chosen_again = ForwardTokens(policy, batch.data, batch.lengths);
    policy.Backward(ScaledTokenLogProbGradient(chosen_again, batch.labels, chosen_scale, ignore_index));
    if (before_chosen_forward) result.chosen_logits = std::move(chosen_again);
    for (auto& [name, gradient] : policy.GetGradients()) {
        auto found = result.gradients.find(name);
        if (found == result.gradients.end()) {
            result.gradients.emplace(name, std::move(gradient));
            continue;
        }
        if (found->second.Shape() != gradient.Shape())
            throw std::runtime_error("Preference Loss (DPO): the two halves' gradients for '" + name +
                                     "' have different shapes");
        found->second = found->second + gradient;
    }
    return result;
}

PreferenceMarginSummary SummarizePreferenceMargins(const Tensor& margins) {
    PreferenceMarginSummary summary;
    const size_t count = margins.NumElements();
    if (count == 0) return summary;
    const float* values = margins.ReadData<float>();
    double sum = 0.0;
    size_t above = 0;
    for (size_t i = 0; i < count; ++i) {
        sum += values[i];
        above += values[i] > 0.0f ? 1 : 0;
    }
    summary.mean_margin = static_cast<float>(sum / static_cast<double>(count));
    summary.reward_accuracy = static_cast<float>(above) / static_cast<float>(count);
    return summary;
}

void PreferenceMarginAccumulator::Add(const Tensor& margins) {
    const size_t count = margins.NumElements();
    if (count == 0) return;
    try {
        const af::dtype type = DeviceHasDouble() ? f64 : f32;
        const af::array values = af::flat(margins.GetSemanticArray()).as(type);
        af::array next = af::join(0, af::sum(values), af::sum((values > 0.0).as(type)));
        last_ = next;
        last_count_ = count;
        if (has_sums_) next = sums_ + next;
        next.eval();
        sums_ = next;
        has_sums_ = true;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PreferenceMarginAccumulator::Add", e));
    }
    pairs_ += count;
}

PreferenceMarginTotals PreferenceMarginAccumulator::Read(std::string_view operation,
                                                         PreferenceMarginSummary* latest) {
    PreferenceMarginTotals out = base_;
    out.pairs += pairs_;
    if (!has_sums_) return out;
    // The log and the epoch report share one transfer, independent of batch size.
    double sums[4]{};
    try {
        af::array data = latest ? af::join(0, sums_, last_) : sums_;
        data.eval();
        if (data.type() == f64) {
            MaterializeArrayFireToHost(data, sums, ArrayFireHostSyncCategory::MetricScalarReadback,
                                       std::string(operation), "arrayfire_column_major");
        } else {
            float narrow[4]{};
            MaterializeArrayFireToHost(data, narrow, ArrayFireHostSyncCategory::MetricScalarReadback,
                                       std::string(operation), "arrayfire_column_major");
            std::copy_n(narrow, 4, sums);
        }
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PreferenceMarginAccumulator::Read", e));
    }
    if (latest && last_count_) {
        latest->mean_margin = static_cast<float>(sums[2] / static_cast<double>(last_count_));
        latest->reward_accuracy = static_cast<float>(sums[3] / static_cast<double>(last_count_));
    }
    out.margin_sum += sums[0];
    out.preferred += static_cast<uint64_t>(sums[1] + 0.5);
    return out;
}

std::string PreferenceRunRefusal(const TrainingConfiguration& config, bool sequence_run) {
    if (!sequence_run || !config.sequence_batch.enabled || !config.sequence_batch.create_causal_lm_targets)
        return "Preference Loss (DPO) trains a language model on token windows: feed it a Tokenizer in causal "
               "windows mode with a Response and a Rejected column, or use another loss";
    return {};
}

std::string PreferenceReferenceCheckpoint(const TrainingConfiguration& config) {
    const auto found = config.loss_params.find("reference_checkpoint");
    if (found == config.loss_params.end()) return {};
    const std::string& value = found->second;
    const size_t first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const size_t last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

namespace {

// The reference model built as the policy was: `folder` loaded into it, else
// (empty) a copy of the policy's parameters.
std::unique_ptr<IExecutableModel> BuildReferenceFrom(const std::string& folder, const TrainingConfiguration& config,
                                                     IExecutableModel& policy, const std::string& tokenizer_sha256,
                                                     std::string& error, std::string* digest = nullptr,
                                                     const std::string& expected = {}) {
    BuiltExecutableModel built = BuildExecutableFromConfig(config);
    if (!built.ok()) {
        error = "the reference model could not be built: " +
                (built.error_message.empty() ? std::string("the model build failed") : built.error_message);
        return nullptr;
    }
    std::unique_ptr<IExecutableModel> reference = std::move(built.model);
    if (!folder.empty()) {
        std::string load_error;
        const auto resolved = ResolveCheckpointFolder(std::filesystem::absolute(folder));
        auto view = resolved.empty() ? std::nullopt : OpenCheckpoint(resolved, load_error);
        if (!view && load_error.empty()) load_error = "checkpoint folder not found";
        if (view && !expected.empty() && view->ModelPayloadDigest() != expected) {
            error = "Preference reference weights changed. Restore the original reference checkpoint.";
            return nullptr;
        }
        if (!view || !view->WarmStart(*reference, tokenizer_sha256, config, load_error)) {
            error = "the reference checkpoint " + folder + " could not be loaded: " + load_error;
            return nullptr;
        }
        if (digest) *digest = view->ModelPayloadDigest();
    } else {
        // Copies that share no storage: the policy's optimizer steps never reach them.
        reference->SetParameters(DeepCopyTensors(policy.GetParameters()));
    }
    reference->SetTokenPadId(policy.TokenPadId());
    reference->SetTraining(false);
    return reference;
}

constexpr const char* kReferenceDigest = "reference_model_sha256";
constexpr const char* kNoReference =
    "Preference tuning needs a reference model: set the loss's Reference checkpoint or the Data Loader's "
    "Initialize from checkpoint";

}  // namespace

std::unique_ptr<IExecutableModel> BuildPreferenceReference(const TrainingConfiguration& config,
                                                           IExecutableModel& policy,
                                                           bool policy_started_from_weights,
                                                           const std::string& tokenizer_sha256, std::string& error) {
    const std::string folder = PreferenceReferenceCheckpoint(config);
    if (folder.empty() && !policy_started_from_weights) {
        error = kNoReference;
        return nullptr;
    }
    return BuildReferenceFrom(folder, config, policy, tokenizer_sha256, error);
}

void PreferenceReferenceIdentity::Record(TrainingRunPlan& plan) const {
    plan.loss_parameters.erase(kReferenceDigest);
    if (digest.empty()) return;
    plan.loss_parameters["reference_checkpoint"] = folder;
    plan.loss_parameters[kReferenceDigest] = digest;
}

PreferenceReferenceIdentity PreferenceReferenceIdentity::FromPlan(const TrainingRunPlan& plan) {
    if (plan.loss != "PreferencePairLoss") return {};
    const auto path = plan.loss_parameters.find("reference_checkpoint");
    const auto sha = plan.loss_parameters.find(kReferenceDigest);
    if (path == plan.loss_parameters.end() || sha == plan.loss_parameters.end()) return {};
    return {path->second, sha->second};
}

void PreferenceReferenceIdentity::AttachForTesting(TrainingConfiguration& config) const {
    config.loss_params.erase(kReferenceDigest);
    if (digest.empty()) return;
    config.loss_params["reference_checkpoint"] = folder;
    config.loss_params[kReferenceDigest] = digest;
}

std::unique_ptr<IExecutableModel> BuildRunPreferenceReference(
    const TrainingConfiguration& config, IExecutableModel& policy, bool started,
    const std::string& tokenizer_sha256, const CheckpointView* resume,
    PreferenceReferenceIdentity& identity, std::string& error, const std::string& warm_digest) {
    identity = {};
    const auto recorded = resume ? PreferenceReferenceIdentity::FromPlan(resume->Runtime().plan)
                                 : PreferenceReferenceIdentity{};
    identity.folder = PreferenceReferenceCheckpoint(config);
    // The warm-start loader has already checked these exact bytes. Freeze a
    // device copy before the first update, avoiding a second file read, hash
    // and upload (and a race if the checkpoint locator is replaced).
    if (started && !resume && !warm_digest.empty() && !config.initialize_from_checkpoint.empty() &&
        (identity.folder.empty() || identity.folder == config.initialize_from_checkpoint)) {
        identity = {std::filesystem::absolute(config.initialize_from_checkpoint).lexically_normal().string(),
                    warm_digest};
        return BuildReferenceFrom({}, config, policy, tokenizer_sha256, error);
    }
    if (identity.folder.empty() && resume) identity.folder = recorded.folder;
    if (identity.folder.empty() && !started) {
        error = resume ? "A resumed preference run needs the original reference checkpoint." : kNoReference;
        return nullptr;
    }
    return BuildReferenceFrom(identity.folder, config, policy, tokenizer_sha256, error, &identity.digest,
                              recorded.digest);
}

std::unique_ptr<IExecutableModel> BuildPreferenceTestReference(const TrainingConfiguration& config,
                                                               IExecutableModel& policy,
                                                               const std::string& tokenizer_sha256,
                                                               std::string& error,
                                                               const TrainingConfiguration* trained) {
    std::string folder = PreferenceReferenceCheckpoint(config);
    std::string expected;
    if (trained) {
        const auto digest = trained->loss_params.find(kReferenceDigest);
        if (digest != trained->loss_params.end()) {
            expected = digest->second;
            if (folder.empty()) folder = PreferenceReferenceCheckpoint(*trained);
        }
    }
    if (folder.empty()) folder = config.initialize_from_checkpoint;
    if (folder.empty()) {
        error = kNoReference;
        return nullptr;
    }
    return BuildReferenceFrom(folder, config, policy, tokenizer_sha256, error, nullptr, expected);
}

}  // namespace cyxwiz
