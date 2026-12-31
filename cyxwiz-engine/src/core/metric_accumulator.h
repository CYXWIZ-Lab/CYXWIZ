#pragma once

// One pass's running loss and metrics, summed on the device (TOFIX242 2.2a,
// TRN-08). A batch adds without waiting for the device; Read() brings the sums
// to the host on the report cadence and at the pass's end. Training and
// evaluation use the same accumulator, for every task kind:
//   - the loss, weighted by its mean denominator (a device scalar: the
//     observations a Mean loss divided by) or by a host weight (Sum: 1);
//   - decision counts (classification, pair, triplet, next token): correct,
//     total (kept on the host when already known), and two refusal counts (a target
//     outside the classes, a non-finite logit), checked at Read();
//   - regression: |error| and error^2 sums in the target's original units;
//     a padded target's over its real elements only, with their count.
// A non-finite loss shows in the summed loss (NaN and infinity propagate), so
// Read() says whether every loss added so far was finite.

#include "metric_totals.h"
#include "regression_target_transform.h"

#include <cyxwiz/loss.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace cyxwiz {

enum class ClassificationDecisionMode;

class MetricAccumulator {
public:
    using Totals = MetricTotals;

    // `loss` is the batch's scalar loss on the device. `device_weight` (may be
    // null) is the loss's mean denominator on the device; otherwise
    // `host_weight` weighs it.
    void AddLoss(const Tensor& loss, const Tensor* device_weight, float host_weight);
    // Return the valid class-index row count when already available on the host.
    std::optional<size_t> AddClassification(const Tensor& predictions, const Tensor& targets, size_t batch_size,
                                            size_t output_width, ClassificationDecisionMode mode,
                                            std::optional<int> ignore_index = std::nullopt, float pair_threshold = 0.0f);
    // A device array of 2 or 4 counts: [correct, total] or [correct, total,
    // targets outside the classes, non-finite logits]; any integer or float type.
    void AddCounts(const af::array& counts);
    // Counts a host computation already made (token tagging's entity metrics).
    void AddHostCounts(uint64_t correct, uint64_t total);
    // A regression batch: predictions and targets hold rows x width values.
    void AddRegression(const Tensor& predictions, const Tensor& targets, size_t rows, size_t width,
                       const RegressionTargetTransform& transform);
    // A padded target's regression batch (TOFIX251 251.14): predictions
    // [batch, steps, ...] (at most 4 axes) and targets of as many values (a
    // [B, T] target against a [B, T, 1] prediction); only each row's first
    // lengths[b] steps count. Their count, sum(m) x F (F the values a step),
    // is added on the device as an s64 (exact on every device), so nothing is
    // read per batch; Read adds it to regression_values. The errors are in the
    // target's own units: a part target has no fitted scaler.
    void AddMaskedRegression(const Tensor& predictions, const Tensor& targets, const SequenceLengths& lengths);
    // Continues a pass from saved totals (a run resumed inside an epoch): the
    // sums then read as the uninterrupted pass's, bit for bit.
    void Restore(const Totals& totals);

    // The sums so far: at most two small device reads, named in the trace
    // `sums_operation` (loss, weights, regression errors) and
    // `counts_operation` (decision counts). Throws when a builder reported a
    // target outside the classes or a non-finite logit.
    Totals Read(std::string_view sums_operation, std::string_view counts_operation);

private:
    af::array sums_;    // [loss_sum, device_weight_sum], followed by [|e| sum, e^2 sum] for regression
    af::array counts_;  // s64 prefix of length 1, 2 or 4: [correct, total, outside, non-finite]
    af::array regression_count_;  // s64 [1]: the real elements of masked regression batches
    bool has_sums_ = false;
    bool has_counts_ = false;
    bool has_regression_count_ = false;
    double host_weight_sum_ = 0.0;
    uint64_t host_correct_ = 0;
    uint64_t host_total_ = 0;
    uint64_t regression_values_ = 0;
    uint64_t batches_ = 0;

    void AddSums(const af::array& values);  // 2 or 4 values in sums_'s order
    void AccumulateCounts(const af::array& counts, uint64_t known_total);
};

}  // namespace cyxwiz
