// MetricAccumulator (TOFIX242 2.2a): a pass's loss and metrics summed on the
// device and read once, against the same sums worked by hand.
#include "../src/core/metric_accumulator.h"

#include <cyxwiz/device.h>
#include <cyxwiz/losses/regression.h>
#include <cyxwiz/sequence_lengths.h>

#include "algorithms/arrayfire_backend_utils.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << "\n";
        std::exit(1);
    }
}

bool Near(double a, double b) { return std::abs(a - b) <= 1e-5 * std::max(1.0, std::abs(b)); }

cyxwiz::Tensor Scalar(float value) { return cyxwiz::Tensor({1}, &value, cyxwiz::DataType::Float32); }

cyxwiz::Tensor Values(const std::vector<float>& values, std::vector<size_t> shape) {
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

af::array Counts(std::vector<float> values) {
    return af::array(static_cast<dim_t>(values.size()), values.data());
}

std::shared_ptr<const cyxwiz::SequenceLengths> Lengths(std::vector<int32_t> lengths, size_t steps) {
    return std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), steps);
}

float MaskedLoss(cyxwiz::RegressionLoss& loss, const cyxwiz::Tensor& predictions, const cyxwiz::Tensor& targets,
                 std::shared_ptr<const cyxwiz::SequenceLengths> lengths) {
    loss.SetSequenceLengths(std::move(lengths));
    return loss.Forward(predictions, targets).ReadData<float>()[0];
}

int g_host_reads = 0;
void CountHostRead(const cyxwiz::ArrayFireHostSyncEvent&) { ++g_host_reads; }

}  // namespace

int main() {
    const auto activation = cyxwiz::Device(cyxwiz::DeviceType::CPU, 0).ActivateExact(true);
    Check(activation.success, "the ArrayFire CPU device activates");

    // A Mean loss weighted by its device denominator: (2 * 1 + 4 * 3) / (1 + 3)
    {
        cyxwiz::MetricAccumulator sums;
        const auto w1 = Scalar(1.0f), w3 = Scalar(3.0f);
        sums.AddLoss(Scalar(2.0f), &w1, 0.0f);
        sums.AddLoss(Scalar(4.0f), &w3, 0.0f);
        const auto totals = sums.Read("test", "test");
        Check(Near(totals.Loss(cyxwiz::Reduction::Mean), 3.5) && Near(totals.weight_sum, 4.0) && totals.finite &&
                  totals.batches == 2,
              "a Mean loss is the device-weighted mean (" + std::to_string(totals.Loss(cyxwiz::Reduction::Mean)) + ")");
    }
    // Host weights, and a Sum loss is the losses' sum
    {
        cyxwiz::MetricAccumulator sums;
        sums.AddLoss(Scalar(1.0f), nullptr, 2.0f);
        sums.AddLoss(Scalar(3.0f), nullptr, 6.0f);
        const auto totals = sums.Read("test", "test");
        Check(Near(totals.Loss(cyxwiz::Reduction::Mean), 20.0 / 8.0), "a Mean loss with host weights");
        cyxwiz::MetricAccumulator summed;
        summed.AddLoss(Scalar(1.5f), nullptr, 1.0f);
        summed.AddLoss(Scalar(2.5f), nullptr, 1.0f);
        Check(Near(summed.Read("test", "test").Loss(cyxwiz::Reduction::Sum), 4.0), "a Sum loss is the losses' sum");
        bool refused = false;
        try {
            sums.AddLoss(Scalar(1.0f), nullptr, -1.0f);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "a negative loss weight is refused");
    }
    // A NaN or infinite loss shows in the sums
    {
        cyxwiz::MetricAccumulator sums;
        sums.AddLoss(Scalar(1.0f), nullptr, 1.0f);
        sums.AddLoss(Scalar(std::numeric_limits<float>::quiet_NaN()), nullptr, 1.0f);
        sums.AddLoss(Scalar(2.0f), nullptr, 1.0f);
        Check(!sums.Read("test", "test").finite, "a NaN loss makes the pass not finite");
        cyxwiz::MetricAccumulator infinite;
        infinite.AddLoss(Scalar(std::numeric_limits<float>::infinity()), nullptr, 1.0f);
        Check(!infinite.Read("test", "test").finite, "an infinite loss makes the pass not finite");
    }
    // Decision counts, as [correct, total] or with the two refusal counts
    {
        cyxwiz::MetricAccumulator sums;
        sums.AddCounts(Counts({3, 4}));
        sums.AddCounts(Counts({1, 4, 0, 0}));
        sums.AddHostCounts(2, 2);
        const auto totals = sums.Read("test", "test");
        Check(totals.correct == 6 && totals.total == 10 && Near(totals.Accuracy(), 0.6), "counts add up");
        cyxwiz::MetricAccumulator outside;
        outside.AddCounts(Counts({1, 2, 1, 0}));
        bool refused = false;
        try {
            (void)outside.Read("test", "test");
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("outside the classes") != std::string::npos;
        }
        Check(refused, "a target outside the classes is refused at the read");
        cyxwiz::MetricAccumulator nonfinite;
        nonfinite.AddCounts(Counts({1, 2, 0, 3}));
        refused = false;
        try {
            (void)nonfinite.Read("test", "test");
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("NaN or infinite") != std::string::npos;
        }
        Check(refused, "non-finite model outputs are refused at the read");
    }
    // Regression: |e| and e^2 over two batches of [2, 2], in original units
    {
        cyxwiz::RegressionTargetTransform none;
        cyxwiz::MetricAccumulator sums;
        sums.AddRegression(Values({1, 2, 3, 4}, {2, 2}), Values({0, 2, 5, 4}, {2, 2}), 2, 2, none);  // e = 1, 0, -2, 0
        sums.AddRegression(Values({0, 0, 0, 0}, {2, 2}), Values({1, 1, 1, 1}, {2, 2}), 2, 2, none);  // e = -1 x 4
        auto totals = sums.Read("test", "test");
        Check(totals.regression_values == 8 && Near(totals.Mae(), 7.0 / 8.0) && Near(totals.Rmse(), std::sqrt(9.0 / 8.0)),
              "MAE and RMSE over every value (" + std::to_string(totals.Mae()) + ", " + std::to_string(totals.Rmse()) +
                  ")");
        cyxwiz::RegressionTargetTransform scaled;
        scaled.enabled = true;
        scaled.resolved = true;
        scaled.scales = {10.0, 1.0};
        cyxwiz::MetricAccumulator original;
        original.AddRegression(Values({1, 2, 3, 4}, {2, 2}), Values({0, 2, 5, 4}, {2, 2}), 2, 2, scaled);  // 10, 0, -20, 0
        totals = original.Read("test", "test");
        Check(Near(totals.Mae(), 30.0 / 4.0) && Near(totals.Rmse(), std::sqrt(500.0 / 4.0)),
              "regression errors in the target's original units");
        original.AddRegression(Values({2, 3}, {1, 2}), Values({1, 1}, {1, 2}), 1, 2, scaled);  // 10, 2
        totals = original.Read("test", "test");
        Check(totals.regression_values == 6 && Near(totals.Mae(), 42.0 / 6.0) &&
                  Near(totals.Rmse(), std::sqrt(604.0 / 6.0)),
              "a shorter last batch reuses both target scales");
    }
    // A padded target (TOFIX251 251.14): only each row's real steps count.
    // MAE and RMSE are the masked L1 and the root of the masked MSE over the
    // same values; the count of real values is exact (added on the device as
    // an s64); nothing is read per batch; a restored pass continues the count.
    {
        // [2, 3, 2]: row 0 has 1 real step, row 1 has 3 (8 real values).
        const auto p1 = Values({1, 2, 9, 9, 9, 9, 0, 1, 2, 3, 4, 5}, {2, 3, 2});
        const auto t1 = Values({0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}, {2, 3, 2});
        // [3, 2] with one value a step, against a [3, 2] target: rows of 2, 1, 2 steps (5 values).
        const auto p2 = Values({0.5f, -1, 7, 2, 2, 3}, {3, 2, 1});
        const auto t2 = Values({0, 0, 0, 1, 1, 1}, {3, 2});
        cyxwiz::MetricAccumulator sums;
        g_host_reads = 0;
        {
            const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
            sums.AddMaskedRegression(p1, t1, *Lengths({1, 3}, 3));
            sums.AddMaskedRegression(p2, t2, *Lengths({2, 1, 2}, 2));
        }
        Check(g_host_reads == 0, "a masked regression batch reads nothing back (" + std::to_string(g_host_reads) + ")");
        const auto totals = sums.Read("test", "test");
        // p1: row 0's first step (1, 2) against 0; row 1's three steps against 1.
        const double abs1 = 1 + 2 + 1 + 0 + 1 + 2 + 3 + 4, sq1 = 1 + 4 + 1 + 0 + 1 + 4 + 9 + 16;
        // p2 rows: (0.5, -1) against (0, 0); the first step 7 against 0; (2, 3) against (1, 1).
        const double abs2 = 0.5 + 1 + 7 + 1 + 2, sq2 = 0.25 + 1 + 49 + 1 + 4;
        Check(totals.regression_values == 13, "the real values are counted exactly (" +
                                                  std::to_string(totals.regression_values) + ")");
        Check(Near(totals.Mae(), (abs1 + abs2) / 13.0) && Near(totals.Rmse(), std::sqrt((sq1 + sq2) / 13.0)),
              "MAE and RMSE over the real values only (" + std::to_string(totals.Mae()) + ", " +
                  std::to_string(totals.Rmse()) + ")");

        cyxwiz::L1Loss l1(cyxwiz::Reduction::Mean);
        cyxwiz::MSELoss mse(cyxwiz::Reduction::Mean);
        cyxwiz::MetricAccumulator one;
        one.AddMaskedRegression(p1, t1, *Lengths({1, 3}, 3));
        const auto first = one.Read("test", "test");
        Check(Near(first.Mae(), MaskedLoss(l1, p1, t1, Lengths({1, 3}, 3))) &&
                  Near(first.Rmse(), std::sqrt(MaskedLoss(mse, p1, t1, Lengths({1, 3}, 3)))),
              "MAE is the masked L1 Loss and RMSE the root of the masked MSE Loss");

        cyxwiz::MetricAccumulator resumed;
        resumed.Restore(first);
        resumed.AddMaskedRegression(p2, t2, *Lengths({2, 1, 2}, 2));
        const auto continued = resumed.Read("test", "test");
        Check(continued.regression_values == totals.regression_values &&
                  continued.absolute_error_sum == totals.absolute_error_sum &&
                  continued.squared_error_sum == totals.squared_error_sum,
              "a restored pass continues the masked sums and count bit for bit");

        bool refused = false;
        try {
            sums.AddMaskedRegression(p1, t1, *Lengths({1, 3, 2}, 3));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "lengths of another batch are refused");
    }
    // A pass resumed from saved totals continues them
    {
        cyxwiz::MetricAccumulator::Totals saved;
        saved.loss_sum = 6.0;
        saved.weight_sum = 3.0;
        saved.correct = 2;
        saved.total = 3;
        saved.batches = 3;
        cyxwiz::MetricAccumulator sums;
        sums.Restore(saved);
        sums.AddLoss(Scalar(4.0f), nullptr, 1.0f);
        sums.AddCounts(Counts({1, 1}));
        const auto totals = sums.Read("test", "test");
        Check(Near(totals.Loss(cyxwiz::Reduction::Mean), 10.0 / 4.0) && totals.correct == 3 && totals.total == 4 &&
                  totals.batches == 4,
              "a restored pass continues its sums");
    }
    // A pass resumed from its saved totals continues them bit for bit as the
    // uninterrupted pass does (TOFIX242 2.6e): the saved sums seed the
    // device's, so the same additions happen in the same order. Kept apart,
    // 1 + (6e-17 + 6e-17) rounds up where (1 + 6e-17) + 6e-17 does not.
    {
        const std::vector<float> losses = {1.0f, 6e-17f, 6e-17f};
        cyxwiz::MetricAccumulator straight, first, resumed;
        for (const float loss : losses) straight.AddLoss(Scalar(loss), nullptr, 1.0f);
        first.AddLoss(Scalar(losses[0]), nullptr, 1.0f);
        resumed.Restore(first.Read("test", "test"));
        for (size_t i = 1; i < losses.size(); ++i) resumed.AddLoss(Scalar(losses[i]), nullptr, 1.0f);
        const auto whole = straight.Read("test", "test");
        const auto continued = resumed.Read("test", "test");
        Check(continued.loss_sum == whole.loss_sum && continued.weight_sum == whole.weight_sum &&
                  continued.batches == whole.batches,
              "a restored pass's sums are the uninterrupted pass's, bit for bit");
    }
    // An odd host count just above 2^24 must survive a Float32-only restore.
    {
        cyxwiz::MetricAccumulator straight, resumed;
        straight.AddLoss(Scalar(1.0f), nullptr, 16777216.0f);
        straight.AddLoss(Scalar(1.0f), nullptr, 1.0f);
        const auto saved = straight.Read("test", "test");
        resumed.Restore(saved);
        Check(saved.weight_sum == 16777217.0 && resumed.Read("test", "test").weight_sum == saved.weight_sum,
              "resume preserves a host count between adjacent floats");
        straight.AddLoss(Scalar(2.0f), nullptr, 2.0f);
        resumed.AddLoss(Scalar(2.0f), nullptr, 2.0f);
        Check(resumed.Read("test", "test").weight_sum == straight.Read("test", "test").weight_sum,
              "resumed host weights still accumulate exactly");
    }
    // Nothing added: zeros, finite
    {
        cyxwiz::MetricAccumulator sums;
        const auto totals = sums.Read("test", "test");
        Check(totals.finite && totals.Loss(cyxwiz::Reduction::Mean) == 0.0 && totals.Accuracy() == 0.0,
              "an empty pass reads zeros");
    }
    std::cout << "MetricAccumulator tests passed\n";
    return 0;
}
