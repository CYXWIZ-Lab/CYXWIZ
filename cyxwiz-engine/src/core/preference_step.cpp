#include "preference_step.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_host_values.h"  // DeviceHasDouble, DeviceError
#include "model_builder.h"
#include "training_checkpoint.h"

#include <cyxwiz/losses/classification.h>
#include <cyxwiz/sequence_lengths.h>

#include <arrayfire.h>

#include <filesystem>
#include <memory>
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

PreferenceStepResult RunPreferenceBatch(IExecutableModel& policy, IExecutableModel& reference, const Batch& batch,
                                        float beta, int ignore_index, bool train,
                                        const std::function<void()>& before_chosen_forward) {
    if (!batch.HasPair()) throw std::runtime_error(kPreferencePairsMissing);
    if (batch.data.Shape().size() != 2 || batch.paired_data.Shape().size() != 2 ||
        batch.data.Shape()[0] != batch.paired_data.Shape()[0])
        throw std::runtime_error("Preference Loss (DPO): the chosen and rejected windows must be [pairs, tokens] "
                                 "with the same number of pairs");
    const size_t pairs = batch.data.Shape()[0];

    // The reference's log-probabilities: forward only.
    const af::array ref_chosen =
        SequenceSums(ForwardTokens(reference, batch.data, batch.lengths), batch.labels, ignore_index);
    const af::array ref_rejected =
        SequenceSums(ForwardTokens(reference, batch.paired_data, batch.paired_lengths), batch.paired_labels,
                     ignore_index);

    // The policy's: chosen first, then rejected (the layers now hold the rejected forward).
    PreferenceStepResult result;
    result.pairs = pairs;
    if (before_chosen_forward) before_chosen_forward();
    result.chosen_logits = ForwardTokens(policy, batch.data, batch.lengths);
    const af::array pi_chosen = SequenceSums(result.chosen_logits, batch.labels, ignore_index);
    const Tensor rejected_logits = ForwardTokens(policy, batch.paired_data, batch.paired_lengths);
    const af::array pi_rejected = SequenceSums(rejected_logits, batch.paired_labels, ignore_index);

    af::array margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected);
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
    af::array weight = (1.0f - af::sigmoid(z)) * (beta / static_cast<float>(pairs));
    weight.eval();
    const Tensor rejected_scale = Tensor::FromSemanticArray(weight, {pairs});
    const Tensor chosen_scale = Tensor::FromSemanticArray(-weight, {pairs});

    const InputGradientUnwanted weights_only(policy);
    policy.Backward(ScaledTokenLogProbGradient(rejected_logits, batch.paired_labels, rejected_scale, ignore_index));
    // The next backward replaces the layers' gradients: keep a copy of these.
    result.gradients = DeepCopyTensors(policy.GetGradients());

    // The chosen window again, so the layers hold its forward for its backward.
    if (before_chosen_forward) before_chosen_forward();
    const Tensor chosen_again = ForwardTokens(policy, batch.data, batch.lengths);
    policy.Backward(ScaledTokenLogProbGradient(chosen_again, batch.labels, chosen_scale, ignore_index));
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
        if (has_sums_) next = sums_ + next;
        next.eval();
        sums_ = next;
        has_sums_ = true;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PreferenceMarginAccumulator::Add", e));
    }
    pairs_ += count;
}

PreferenceMarginTotals PreferenceMarginAccumulator::Read(std::string_view operation) {
    PreferenceMarginTotals out = base_;
    out.pairs += pairs_;
    if (!has_sums_) return out;
    double sums[2] = {0.0, 0.0};
    try {
        af::array data = sums_;
        data.eval();
        if (data.type() == f64) {
            MaterializeArrayFireToHost(data, sums, ArrayFireHostSyncCategory::MetricScalarReadback,
                                       std::string(operation), "arrayfire_column_major");
        } else {
            float narrow[2] = {0.0f, 0.0f};
            MaterializeArrayFireToHost(data, narrow, ArrayFireHostSyncCategory::MetricScalarReadback,
                                       std::string(operation), "arrayfire_column_major");
            sums[0] = narrow[0];
            sums[1] = narrow[1];
        }
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PreferenceMarginAccumulator::Read", e));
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
                                                     std::string& error) {
    BuiltExecutableModel built = BuildExecutableFromConfig(config);
    if (!built.ok()) {
        error = "the reference model could not be built: " +
                (built.error_message.empty() ? std::string("the model build failed") : built.error_message);
        return nullptr;
    }
    std::unique_ptr<IExecutableModel> reference = std::move(built.model);
    if (!folder.empty()) {
        std::string load_error;
        if (!LoadWarmStartCheckpoint(std::filesystem::absolute(folder), *reference, tokenizer_sha256, config,
                                     load_error)) {
            error = "the reference checkpoint " + folder + " could not be loaded: " + load_error;
            return nullptr;
        }
    } else {
        // Copies that share no storage: the policy's optimizer steps never reach them.
        reference->SetParameters(DeepCopyTensors(policy.GetParameters()));
    }
    reference->SetTokenPadId(policy.TokenPadId());
    reference->SetTraining(false);
    return reference;
}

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

std::unique_ptr<IExecutableModel> BuildPreferenceTestReference(const TrainingConfiguration& config,
                                                               IExecutableModel& policy,
                                                               const std::string& tokenizer_sha256,
                                                               std::string& error) {
    std::string folder = PreferenceReferenceCheckpoint(config);
    if (folder.empty()) {
        TrainingConfiguration start = config;
        start.loss_params["reference_checkpoint"] = config.initialize_from_checkpoint;
        folder = PreferenceReferenceCheckpoint(start);
    }
    if (folder.empty()) {
        error = kNoReference;
        return nullptr;
    }
    return BuildReferenceFrom(folder, config, policy, tokenizer_sha256, error);
}

}  // namespace cyxwiz
