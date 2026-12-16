#pragma once

// One pass's running loss and metrics as read to the host
// (MetricAccumulator::Read), and what a resume checkpoint keeps of an epoch
// in progress (training_checkpoint.h, TOFIX242 2.6e). No device types here:
// checkpoint readers include it without ArrayFire.

#include <cyxwiz/losses/loss_base.h>

#include <cstdint>

namespace cyxwiz {

struct MetricTotals {
    double loss_sum = 0.0;    // the weighted loss sum (Sum reduction: the losses' sum)
    double weight_sum = 0.0;  // the weights summed (host and device)
    uint64_t correct = 0;
    uint64_t total = 0;
    double absolute_error_sum = 0.0;
    double squared_error_sum = 0.0;
    uint64_t regression_values = 0;
    bool finite = true;  // every loss added was finite
    uint64_t batches = 0;

    // The pass's loss: the weighted mean (Mean), or the sum (Sum).
    double Loss(Reduction reduction) const;
    double Accuracy() const { return total > 0 ? static_cast<double>(correct) / static_cast<double>(total) : 0.0; }
    double Mae() const { return regression_values > 0 ? absolute_error_sum / static_cast<double>(regression_values) : 0.0; }
    double Rmse() const;
};

// A preference (DPO) pass's margins as read to the host: their sum, the
// pairs with a margin above 0 and the pairs seen.
struct PreferenceMarginTotals {
    double margin_sum = 0.0;
    uint64_t preferred = 0;
    uint64_t pairs = 0;

    double MeanMargin() const { return pairs > 0 ? margin_sum / static_cast<double>(pairs) : 0.0; }
    double RewardAccuracy() const {
        return pairs > 0 ? static_cast<double>(preferred) / static_cast<double>(pairs) : 0.0;
    }
};

}  // namespace cyxwiz
