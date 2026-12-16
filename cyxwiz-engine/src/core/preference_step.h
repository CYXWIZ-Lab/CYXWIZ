#pragma once

// The preference-tuning step (DPO, Rafailov et al. 2023) on one batch of
// chosen / rejected token windows. The policy is the model being trained;
// the reference is a frozen copy of where it started (the SFT model). For
// pair b, with pi and ref the summed log-probabilities of each answer's
// counted targets:
//   margin[b] = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
//   loss      = mean_b -log sigmoid(beta * margin[b])
// The training step runs three policy forwards: the chosen window (for its
// log-probability), the rejected window (then its backward: the layers hold
// that forward), and the chosen window again (then its backward). Each
// backward replaces the layers' gradients, so the two are copied and summed.

#include "dataset_batcher.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "metric_totals.h"

#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace cyxwiz {

struct PreferenceStepResult {
    Tensor loss;           // [1] float32: the mean over the batch's pairs
    Tensor margins;        // [pairs] float32
    Tensor chosen_logits;  // the policy's output on the chosen window (token metrics)
    // The loss's gradients for the policy's parameters, the two halves
    // summed; empty when the step does not train.
    std::map<std::string, Tensor> gradients;
    size_t pairs = 0;
};

// One batch of pairs. train: the gradients are taken (the policy is left in
// whatever mode the caller set; training mode for a training step, eval mode
// for validation). The reference is only run forward. before_chosen_forward,
// when set, is called before each forward of the chosen window, so a caller
// can reseed dropout and the two chosen forwards draw the same masks.
// Throws when the batch holds no pairs.
PreferenceStepResult RunPreferenceBatch(IExecutableModel& policy, IExecutableModel& reference, const Batch& batch,
                                        float beta, int ignore_index, bool train,
                                        const std::function<void()>& before_chosen_forward = {});

// The batch's mean margin and the share of pairs whose margin is above 0
// (the reward accuracy). Reads the margins to the host.
struct PreferenceMarginSummary {
    float mean_margin = 0.0f;
    float reward_accuracy = 0.0f;
};
PreferenceMarginSummary SummarizePreferenceMargins(const Tensor& margins);

// One pass's margins (the epoch's mean margin and reward accuracy): their sum
// and the pairs above 0 summed on the device, read with the pass's other sums.
class PreferenceMarginAccumulator {
public:
    void Add(const Tensor& margins);
    // Continues a pass from saved totals (a run resumed inside an epoch).
    void Restore(const PreferenceMarginTotals& totals) { base_ = totals; }
    // The totals so far: one small device read, named `operation` in the trace.
    PreferenceMarginTotals Read(std::string_view operation);

private:
    af::array sums_;  // [margin sum, pairs above 0]
    bool has_sums_ = false;
    uint64_t pairs_ = 0;
    PreferenceMarginTotals base_;
};

// A copy of every tensor that shares no storage with the source (a later
// backward or optimizer step cannot change it).
std::map<std::string, Tensor> DeepCopyTensors(const std::map<std::string, Tensor>& tensors);

// The message a run with the Preference Loss gets when its batches hold no
// pairs.
inline constexpr const char* kPreferencePairsMissing =
    "Preference Loss (DPO) needs token-window pairs: set the Tokenizer's Rejected column";

// Why a run cannot train with the Preference Loss, or empty when it can.
// sequence_run: the run's batches are token windows.
std::string PreferenceRunRefusal(const TrainingConfiguration& config, bool sequence_run);

// The loss's Reference checkpoint folder, trimmed; empty when none is set.
std::string PreferenceReferenceCheckpoint(const TrainingConfiguration& config);

// The frozen reference model, built as the policy was and in eval mode: the
// loss's Reference checkpoint loaded into it (the tokenizer checked as a warm
// start checks it), else a copy of the policy's parameters when the policy
// started from a checkpoint or a weights file (policy_started_from_weights:
// call after that load). nullptr with the reason in error otherwise.
std::unique_ptr<IExecutableModel> BuildPreferenceReference(const TrainingConfiguration& config,
                                                           IExecutableModel& policy,
                                                           bool policy_started_from_weights,
                                                           const std::string& tokenizer_sha256, std::string& error);

// The reference for testing a trained model (Run Test): the loss's Reference
// checkpoint, else the Data Loader's Initialize from checkpoint (the weights
// the run started from). A copy of the tested model would make every margin
// 0, so with neither set it refuses as a run does.
std::unique_ptr<IExecutableModel> BuildPreferenceTestReference(const TrainingConfiguration& config,
                                                               IExecutableModel& policy,
                                                               const std::string& tokenizer_sha256,
                                                               std::string& error);

}  // namespace cyxwiz
