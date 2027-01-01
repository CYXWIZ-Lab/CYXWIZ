// MetricAccumulator (TOFIX242 2.2a): a pass's loss and metrics summed on the
// device and read once, against the same sums worked by hand.
#include "../src/core/classification_decision.h"
#include "../src/core/metric_accumulator.h"
#include "../src/core/preprocessing_state.h"
#include "../src/core/regression_target_transform.h"
#include "../src/core/training_pass.h"
#include "computation_truth/test_device_selection.h"

#include <cyxwiz/device.h>
#include <cyxwiz/losses/classification.h>
#include <cyxwiz/losses/regression.h>
#include <cyxwiz/sequence_lengths.h>

#include "algorithms/arrayfire_backend_utils.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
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
uint64_t g_last_read_bytes = 0;
uint64_t g_first_read_bytes = 0;
void CountHostRead(const cyxwiz::ArrayFireHostSyncEvent& event) {
    if (g_host_reads == 0) g_first_read_bytes = event.bytes;
    ++g_host_reads;
    g_last_read_bytes = event.bytes;
}

void CheckTargetTransform() {
    cyxwiz::FittedPreprocessingState state;
    state.operator_name = "StandardScaler";
    state.fit_rows = 4;
    state.input_schema_fingerprint = "regression";
    state.features = {{"first", "float", {{"mean", 10.0}, {"scale", 2.0}}, {}},
                      {"second", "float", {{"mean", -3.0}, {"scale", 4.0}}, {}}};
    const auto path = std::filesystem::temp_directory_path() /
        ("cyxwiz_metric_scaler_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".cyxstate.json");
    std::string error;
    Check(cyxwiz::SaveFittedPreprocessingState(path.string(), state, error), "save fitted target scaler");
    cyxwiz::RegressionTargetTransform transform;
    transform.enabled = true;
    transform.operator_name = state.operator_name;
    transform.state_path = path.string();
    transform.target_columns = {"first", "wrong"};
    const bool failed_cleanly = !cyxwiz::ResolveRegressionTargetTransform(transform, error) &&
                                !transform.resolved && transform.offsets.empty() && transform.scales.empty() &&
                                error.find("wrong") != std::string::npos;
    transform.target_columns[1] = "second";
    const bool loaded = cyxwiz::ResolveRunTargetTransform(transform, 2, error);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    Check(failed_cleanly, "a second-column mismatch publishes no partial scaler");
    Check(loaded && transform.InverseValue(2.0, 0) == 14.0 && transform.InverseValue(0.5, 1) == -1.0,
          "the corrected target order restores the original units");
    Check(!cyxwiz::ResolveRunTargetTransform(transform, 1, error) &&
              cyxwiz::ResolveRunTargetTransform(transform, 2, error) && error.empty(),
          "a valid resolved scaler survives a width mismatch without reopening its artifact");
    for (const double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        auto invalid = transform;
        invalid.scales[1] = bad;
        Check(!cyxwiz::ResolveRunTargetTransform(invalid, 2, error) && !invalid.resolved &&
                  error.find("second") != std::string::npos,
              "an invalid in-memory target scale cannot enter regression metrics");
    }
    auto invalid = transform;
    invalid.offsets[0] = std::numeric_limits<double>::infinity();
    Check(!cyxwiz::ResolveRunTargetTransform(invalid, 2, error) && !invalid.resolved,
          "a nonfinite target offset cannot enter inverse prediction");
    invalid = transform;
    invalid.offsets.pop_back();
    Check(!cyxwiz::ResolveRunTargetTransform(invalid, 2, error) && !invalid.resolved &&
              invalid.InverseValue(1.0, 1) == 1.0,
          "a missing offset invalidates the scaler before inverse prediction");
}

}  // namespace

int main() {
    std::optional<cyxwiz::test::RequestedTestDevice> request;
    if (!cyxwiz::test::ReadRequestedTestDevice(request)) return 1;
    const cyxwiz::test::RequestedTestDevice cpu{cyxwiz::DeviceType::CPU, 0, "cpu"};
    if (!cyxwiz::test::ActivateTestDevice(request.value_or(cpu))) return 1;
    CheckTargetTransform();
    const size_t sum_bytes = af::isDoubleAvailable(af::getDevice()) ? sizeof(double) : sizeof(float);

    // A Mean loss weighted by its device denominator: (2 * 1 + 4 * 3) / (1 + 3)
    {
        cyxwiz::MetricAccumulator sums;
        const auto w1 = Scalar(1.0f), w3 = Scalar(3.0f);
        g_host_reads = 0;
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
        sums.AddLoss(Scalar(2.0f), &w1, 0.0f);
        sums.AddLoss(Scalar(4.0f), &w3, 0.0f);
        Check(g_host_reads == 0, "loss totals stay on the device until a report");
        const auto totals = sums.Read("test", "test");
        Check(g_host_reads == 1 && g_last_read_bytes == 2 * sum_bytes,
              "a loss-only report reads just weighted loss and weight");
        Check(Near(totals.Loss(cyxwiz::Reduction::Mean), 3.5) && Near(totals.weight_sum, 4.0) && totals.finite &&
                  totals.batches == 2,
              "a Mean loss is the device-weighted mean (" + std::to_string(totals.Loss(cyxwiz::Reduction::Mean)) + ")");

        cyxwiz::MetricAccumulator resumed;
        resumed.Restore(totals);
        Check(resumed.Read("test", "test").loss_sum == 14.0 && g_last_read_bytes == 2 * sum_bytes,
              "a restored loss-only report retains two sums");
        // The first regression batch extends the sums. Both host and device
        // weights must keep those error terms intact on later batches.
        resumed.AddRegression(Values({3, 4}, {1, 2}), Values({1, 5}, {1, 2}), 1, 2, {});
        resumed.AddLoss(Scalar(3.0f), nullptr, 2.0f);
        const auto mixed = resumed.Read("test", "test");
        Check(g_last_read_bytes == 4 * sum_bytes && mixed.loss_sum == 20.0 && mixed.weight_sum == 6.0 &&
                  mixed.absolute_error_sum == 3.0 && mixed.squared_error_sum == 5.0 && mixed.regression_values == 2,
              "adding regression preserves loss totals and records both errors");
        cyxwiz::MetricAccumulator restored;
        restored.Restore(mixed);
        restored.AddLoss(Scalar(4.0f), &w1, 0.0f);
        const auto continued = restored.Read("test", "test");
        Check(g_last_read_bytes == 4 * sum_bytes && continued.loss_sum == 24.0 && continued.weight_sum == 7.0 &&
                  continued.absolute_error_sum == 3.0 && continued.squared_error_sum == 5.0 &&
                  continued.regression_values == 2,
              "a restored regression pass keeps all four sums");
        restored.Restore(totals);
        const auto merged = restored.Read("test", "test");
        Check(g_last_read_bytes == 4 * sum_bytes && merged.loss_sum == 38.0 && merged.weight_sum == 11.0 &&
                  merged.absolute_error_sum == 3.0 && merged.squared_error_sum == 5.0 && merged.regression_values == 2,
              "restoring loss-only totals into a regression pass preserves errors");
    }
    // Host denominators only need one device sum. Mixed and resumed passes
    // must pad the shorter operand without adding loss into another slot.
    {
        cyxwiz::MetricAccumulator sums;
        const auto two = Scalar(2.f);
        g_host_reads = 0;
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
        sums.AddLoss(Scalar(3.f), nullptr, 2.f);
        sums.AddLoss(Scalar(4.f), nullptr, 3.f);
        Check(g_host_reads == 0, "known loss denominators cause no batch readbacks");
        const auto saved = sums.Read("test", "test");
        Check(g_host_reads == 1 && g_last_read_bytes == sum_bytes && saved.loss_sum == 18.0 &&
                  saved.weight_sum == 5.0 && saved.batches == 2,
              "a host-weighted pass reads one loss scalar");
        cyxwiz::MetricAccumulator restored;
        restored.Restore(saved);
        for (auto* pass : {&sums, &restored}) {
            pass->AddLoss(Scalar(7.f), &two, 0.f);
            pass->AddLoss(Scalar(1.f), nullptr, 5.f);
            const auto mixed = pass->Read("test", "test");
            Check(g_last_read_bytes == 2 * sum_bytes && mixed.loss_sum == 37.0 &&
                      mixed.weight_sum == 12.0 && mixed.batches == 4,
                  "a device denominator promotes one scalar to two, including after resume");
        }
        cyxwiz::MetricAccumulator regression;
        regression.AddLoss(Scalar(3.f), nullptr, 2.f);
        regression.AddRegression(Values({9, 4}, {1, 2}), Values({6, 0}, {1, 2}), 1, 2, {});
        regression.AddLoss(Scalar(1.f), nullptr, 5.f);
        const auto four = regression.Read("test", "test");
        Check(g_last_read_bytes == 4 * sum_bytes && four.loss_sum == 11.0 && four.weight_sum == 7.0 &&
                  four.absolute_error_sum == 7.0 && four.squared_error_sum == 25.0,
              "a regression batch promotes one scalar to four, and a later scalar keeps the errors intact");
        cyxwiz::MetricAccumulator summed;
        summed.AddLoss(Scalar(2.5f), nullptr, 1.f);
        summed.AddLoss(Scalar(1.5f), nullptr, 1.f);
        Check(summed.Read("test", "test").Loss(cyxwiz::Reduction::Sum) == 4.0 && g_last_read_bytes == sum_bytes,
              "Sum needs one scalar without a denominator slot");
    }
    // A supplied CE loss can have a different ignore policy than row
    // accuracy. Reuse only a proven common denominator, including at 1x.
    {
        const std::vector<cyxwiz::Tensor> scores{Values(std::vector<float>(8, 0.f), {4, 2})};
        const std::vector<std::string> tags;
        const auto check = [&](cyxwiz::CrossEntropyLoss& loss, int accumulation, bool same_count,
                               double expected_weight, bool empty = false) {
            cyxwiz::TrainingConfiguration config;
            config.loss_type = gui::NodeType::CrossEntropyLoss;
            config.loss_params["ignore_index"] = "1";
            config.output_size = 2;
            config.grad_accum_steps = accumulation;
            cyxwiz::RunObjective objective(config, loss, nullptr);
            cyxwiz::ObjectivePass pass(objective, tags, false);
            const int32_t ids[] = {empty ? 1 : 0, 1, 1, 1};
            cyxwiz::Batch batch;
            batch.size = 4;
            batch.labels = cyxwiz::Tensor({4}, ids, cyxwiz::DataType::Int32);
            cyxwiz::TrainingStepInput step;
            step.batch = &batch;
            step.size = batch.size;
            step.targets = &batch.labels;
            const auto values = pass.Forward(scores, step);
            g_host_reads = 0;
            const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
            const auto weight = pass.Add(values, scores, step, true);
            Check(weight.device && weight.device == loss.GetLastMeanReductionDenominator() &&
                      weight.known_on_host == (same_count && accumulation > 1) &&
                      (!weight.known_on_host || weight.host == expected_weight),
                  "gradient accumulation requires the loss's own ignore index and weighting");
            Check(g_host_reads == 0, "adding a reporting loss must not download scalars");
            pass.Read("loss", "accuracy");
            const auto& totals = pass.First().totals;
            Check(g_host_reads == 2 && g_first_read_bytes == (same_count && !empty ? 1 : 2) * sum_bytes &&
                      g_last_read_bytes == sizeof(float),
                  "reporting uses one loss scalar only for a known positive denominator");
            Check(totals.finite && totals.total == (empty ? 0 : 1) && totals.weight_sum == expected_weight &&
                      Near(totals.loss_sum, expected_weight * std::log(2.0)),
                  "accuracy and loss each retain their own effective count");
        };
        cyxwiz::CrossEntropyLoss plain(cyxwiz::Reduction::Mean, 1);
        cyxwiz::CrossEntropyLoss mismatch(cyxwiz::Reduction::Mean, 0);
        cyxwiz::CrossEntropyLoss weighted(cyxwiz::Reduction::Mean, 1, {2.f, 4.f});
        cyxwiz::CrossEntropyLoss smoothed(cyxwiz::Reduction::Mean, 1, {}, 0.2f);
        check(plain, 1, true, 1.0);
        check(plain, 4, true, 1.0);
        check(plain, 4, true, 0.0, true);
        check(mismatch, 4, false, 3.0);
        check(weighted, 4, false, 2.0);
        check(smoothed, 4, false, 1.0);
    }
    // Two equally sized batches with different numbers of valid NLL
    // targets. A row-weighted mean would report 3 instead of 3.5.
    {
        cyxwiz::MetricAccumulator sums;
        cyxwiz::NLLLoss nll;
        cyxwiz::Loss& loss = nll;
        const auto add = [&](const std::vector<int32_t>& ids, float log_probability) {
            const cyxwiz::Tensor targets({ids.size()}, ids.data(), cyxwiz::DataType::Int32);
            const auto prediction = Values(std::vector<float>(ids.size() * 2, log_probability), {ids.size(), 2});
            const auto value = loss.Forward(prediction, targets);
            sums.AddLoss(value, loss.GetLastMeanReductionDenominator(), static_cast<float>(ids.size()));
        };
        add({0, -100, -100}, -2.f);
        add({0, 1, 0}, -4.f);
        const auto totals = sums.Read("test", "test");
        Check(totals.finite && Near(totals.weight_sum, 4.0) && Near(totals.Loss(loss.GetReduction()), 3.5),
              "NLL pass weights must exclude ignored labels across batches");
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
    // A zero-mass microbatch must not poison a valid accumulation window.
    {
        const auto zero = Scalar(0.f);
        const auto two = Scalar(2.f);
        const auto nan = Scalar(std::numeric_limits<float>::quiet_NaN());
        cyxwiz::MetricAccumulator sums;
        sums.AddLoss(nan, &zero, 0.f);
        sums.AddLoss(Scalar(1.5f), &two, 0.f);
        sums.AddLoss(nan, &zero, 0.f);
        const auto kept = sums.Read("test", "test");
        Check(kept.finite && kept.weight_sum == 2.0 && kept.loss_sum == 3.0,
              "undefined means for ignored rows have no mass");
        sums.AddLoss(nan, &two, 0.f);
        Check(!sums.Read("test", "test").finite, "a NaN with positive mass must still fail");
        cyxwiz::MetricAccumulator infinite;
        infinite.AddLoss(Scalar(std::numeric_limits<float>::infinity()), &zero, 0.f);
        Check(!infinite.Read("test", "test").finite, "an infinite value is not an empty mean");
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
    // An overflowing device weight can leave the numerator finite. Reporting
    // a perfect zero loss in that case would hide an invalid training pass.
    {
        cyxwiz::MetricAccumulator sums;
        const auto heavy = Scalar(2.0e38f);
        sums.AddLoss(Scalar(0.25f), &heavy, 0.0f);
        sums.AddLoss(Scalar(0.25f), &heavy, 0.0f);
        auto totals = sums.Read("test", "test");
        if (sum_bytes == sizeof(double)) {
            Check(totals.finite && Near(totals.Loss(cyxwiz::Reduction::Mean), 0.25),
                  "wide totals retain the weighted mean");
        } else {
            Check(!totals.finite && !std::isfinite(totals.Loss(cyxwiz::Reduction::Mean)),
                  "overflowing device weights invalidate the mean");
        }
        totals.weight_sum = std::numeric_limits<double>::infinity();
        cyxwiz::MetricAccumulator restored;
        restored.Restore(totals);
        const auto invalid = restored.Read("test", "test");
        Check(!invalid.finite && !std::isfinite(invalid.Loss(cyxwiz::Reduction::Mean)),
              "an invalid restored denominator cannot produce a finite mean");
    }
    // Accuracy ignores its own sentinel and counts labels without a loss
    // denominator. Keep Int64 comparisons intact on both residency paths.
    {
        const auto scores = Values({2, 2, 0, 1, 1, 0, 0, 1}, {4, 2});  // winners 0, 1, 0, 1
        const auto check = [&](const cyxwiz::Tensor& labels, int ignore, size_t correct, size_t total) {
            g_host_reads = 0;
            const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
            const size_t device_counts = labels.HasCurrentHostData() ? 1 : 2;
            cyxwiz::MetricAccumulator sums;
            const auto known = sums.AddClassification(scores, labels, 4, 2,
                                                       cyxwiz::ClassificationDecisionMode::MulticlassScores, ignore);
            Check(known.has_value() == (device_counts == 1) && (!known || *known == total),
                  "only current host IDs supply the reusable row count");
            const auto decision = cyxwiz::BuildClassificationDecisionScalar(
                scores, labels, 4, 2, cyxwiz::ClassificationDecisionMode::MulticlassScores, ignore);
            Check(g_host_reads == 0, "classification must not download device labels or scores");
            const auto totals = sums.Read("test", "test");
            const auto bytes = device_counts == 1 ? sizeof(float) : device_counts * sizeof(int64_t);
            Check(g_host_reads == 1 && g_last_read_bytes == bytes &&
                      totals.correct == correct && totals.total == total,
                  "a pass reads only the missing decision counts");
            const auto counts = cyxwiz::ReadClassificationDecisionScalar(decision);
            Check(counts.correct == correct && counts.total == total, "classification must count current labels");
        };
        const int32_t ids[] = {0, 1, -100, 0};
        cyxwiz::Tensor labels({4}, ids, cyxwiz::DataType::Int32);
        check(labels, -100, 2, 3);
        labels.MutableData<int32_t>()[2] = 1;
        check(labels, 1, 1, 2);
        const int64_t wide[] = {int64_t{1} << 32, (int64_t{1} << 32) - 100, 0, -100};
        const cyxwiz::Tensor host({4}, wide, cyxwiz::DataType::Int64);
        check(host, -100, 1, 3);
        labels.SetFromSemanticArray(host.GetSemanticArray(), {4});
        check(labels, -100, 1, 3);
        for (const int32_t ignore : {-100, 1}) {
            const int32_t ignored[] = {ignore, ignore, ignore, ignore};
            const cyxwiz::Tensor all_ignored({4}, ignored, cyxwiz::DataType::Int32);
            check(all_ignored, ignore, 0, 0);
            labels.SetFromSemanticArray(all_ignored.GetSemanticArray(), {4});
            check(labels, ignore, 0, 0);
        }
    }
    // Known denominators stay on the host. Partial, complete and validated
    // device counts may follow each other, including after a checkpoint.
    {
        constexpr auto mode = cyxwiz::ClassificationDecisionMode::MulticlassScores;
        const auto scores = Values({2, 2, 0, 1, 1, 0, 0, 1}, {4, 2});
        const int32_t ids[] = {0, 1, -100, 0};
        const cyxwiz::Tensor labels({4}, ids, cyxwiz::DataType::Int32);
        const auto device = cyxwiz::Tensor::FromSemanticArray(labels.GetSemanticArray(), {4});
        Check(labels.HasCurrentHostData() && !device.HasCurrentHostData(), "fixture needs both label residencies");
        cyxwiz::MetricAccumulator sums;
        g_host_reads = 0;
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
        sums.AddClassification(scores, labels, 4, 2, mode, -100);  // 2/3
        sums.AddClassification(scores, device, 4, 2, mode);         // 2/4
        Check(g_host_reads == 0, "a device target without masking has a known count");
        const auto saved = sums.Read("test", "test");
        Check(saved.correct == 4 && saved.total == 7 && g_host_reads == 1 && g_last_read_bytes == sizeof(float),
              "known batch totals need one exact device counter");
        cyxwiz::MetricAccumulator restored;
        restored.Restore(saved);
        for (auto* pass : {&sums, &restored}) {
            pass->AddClassification(scores, device, 4, 2, mode, -100);  // 2/3
            pass->AddClassification(scores, labels, 4, 2, mode, 1);      // 1/3
            pass->AddCounts(Counts({1, 2, 0, 0}));
            pass->AddClassification(scores, labels, 4, 2, mode, -100);   // 2/3
            const auto totals = pass->Read("test", "test");
            Check(totals.correct == 10 && totals.total == 18 && g_last_read_bytes == 4 * sizeof(int64_t),
                  "mixed decision widths and restored totals add without scalar broadcasting");
        }
        cyxwiz::MetricAccumulator invalid;
        invalid.AddClassification(scores, labels, 4, 2, mode, -100);
        invalid.AddCounts(Counts({0, 1, 0, 1}));
        bool refused = false;
        try {
            (void)invalid.Read("test", "test");
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("NaN or infinite") != std::string::npos;
        }
        Check(refused, "a known total cannot hide a non-finite token counter");

        // A saved or host count can put the next addition at the exact
        // Float32 boundary without allocating a 16-million-row batch.
        cyxwiz::MetricAccumulator boundary;
        constexpr uint64_t limit = uint64_t{1} << 24;
        boundary.AddHostCounts(limit - 3, limit - 3);
        boundary.AddClassification(scores, labels, 4, 2, mode, -100);
        const auto at = boundary.Read("test", "test");
        Check(at.correct == limit - 1 && at.total == limit && g_last_read_bytes == sizeof(float),
              "the last exactly representable row count stays compact");
        boundary.AddClassification(scores, labels, 4, 2, mode, -100);
        const auto beyond = boundary.Read("test", "test");
        Check(beyond.correct == limit + 1 && beyond.total == limit + 3 && g_last_read_bytes == sizeof(int64_t),
              "the running count must widen before an addition beyond the exact Float32 range");

        cyxwiz::MetricAccumulator full;
        full.AddHostCounts(0, (std::numeric_limits<uint64_t>::max)());
        refused = false;
        try {
            full.AddClassification(scores, labels, 4, 2, mode, -100);
        } catch (const std::overflow_error&) {
            refused = true;
        }
        Check(refused && full.Read("test", "test").correct == 0, "a host count overflow cannot partly add a batch");
        full.AddClassification(scores, device, 4, 2, mode, -100);
        refused = false;
        try {
            (void)full.Read("test", "test");
        } catch (const std::overflow_error&) {
            refused = true;
        }
        Check(refused, "an overflowing combined total cannot wrap at report time");
        refused = false;
        try {
            const auto rows = static_cast<size_t>((std::numeric_limits<dim_t>::max)()) / 2 + 1;
            sums.AddClassification(scores, labels, rows, 2, mode);
        } catch (const std::overflow_error&) {
            refused = true;
        }
        Check(refused, "a row count exceeding the ArrayFire shape limit is rejected before reshape");
    }
    // A known denominator also applies to dense and binary targets. A
    // masked integer batch over the host scan bound stays on-device.
    {
        using Mode = cyxwiz::ClassificationDecisionMode;
        cyxwiz::MetricAccumulator sums;
        const auto scores = Values({0, 1, 0, 0}, {2, 2});
        const auto dense = Values({0, 1, 0, 1}, {2, 2});
        const auto truth = Values({1, 0}, {2, 1});
        g_host_reads = 0;
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
        sums.AddClassification(scores, dense, 2, 2, Mode::MulticlassScores, 1);
        sums.AddClassification(Values({0, -1}, {2, 1}), truth, 2, 1, Mode::BinaryLogit);
        sums.AddClassification(Values({0.5f, 0.6f}, {2, 1}), truth, 2, 1, Mode::BinaryProbability);
        const auto totals = sums.Read("test", "test");
        Check(totals.correct == 4 && totals.total == 6 && g_host_reads == 1 && g_last_read_bytes == sizeof(float),
              "dense and binary targets preserve thresholds and count every row");
        constexpr size_t rows = 4097;
        std::vector<int32_t> ids(rows, 0);
        ids.back() = -100;
        const cyxwiz::Tensor labels({rows}, ids.data(), cyxwiz::DataType::Int32);
        cyxwiz::MetricAccumulator masked;
        masked.AddClassification(Values(std::vector<float>(rows * 2, 1.0f), {rows, 2}), labels, rows, 2,
                                 Mode::MulticlassScores, -100);
        const auto large = masked.Read("test", "test");
        Check(large.correct == rows - 1 && large.total == rows - 1 && g_host_reads == 2 &&
                  g_last_read_bytes == 2 * sizeof(int64_t),
              "large masked batches keep both decision counters on the device");
    }
    // Decision counts, as [correct, total] or with the two refusal counts
    {
        cyxwiz::MetricAccumulator classifier;
        g_host_reads = 0;
        {
            const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostRead);
            classifier.AddCounts(Counts({3, 4}));
            classifier.AddCounts(Counts({2, 3}));
            Check(g_host_reads == 0, "decision counts stay on the device until the report");
            const auto result = classifier.Read("test", "test");
            Check(result.correct == 5 && result.total == 7 && g_host_reads == 1 &&
                      g_last_read_bytes == 2 * sizeof(int64_t),
                  "a classification report reads only two exact counters");
        }
        cyxwiz::MetricAccumulator sums;
        sums.AddCounts(Counts({3, 4}));
        sums.AddCounts(Counts({1, 4, 0, 0}));
        sums.AddHostCounts(2, 2);
        const auto totals = sums.Read("test", "test");
        Check(totals.correct == 6 && totals.total == 10 && Near(totals.Accuracy(), 0.6), "counts add up");
        sums.AddCounts(Counts({1, 2}));
        const auto mixed = sums.Read("test", "test");
        Check(mixed.correct == 7 && mixed.total == 12, "two counters can follow four counters");
        cyxwiz::MetricAccumulator outside;
        outside.AddCounts(Counts({2, 3}));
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
        nonfinite.AddCounts(Counts({2, 3}));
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

        cyxwiz::MetricAccumulator flattened;
        flattened.AddRegression(Values({1, 2, 3, 4}, {4}), Values({0, 2, 5, 4}, {2, 2}), 2, 2, scaled);
        const auto reshaped = flattened.Read("test", "test");
        Check(Near(reshaped.Mae(), 30.0 / 4.0) && Near(reshaped.Rmse(), std::sqrt(500.0 / 4.0)),
              "a flat prediction and matrix target keep their row order");

        const auto pair = Values({1, 2}, {1, 2});
        bool refused = false;
        try {
            // Without the guard the product wraps to the two values in pair.
            sums.AddRegression(pair, pair, (std::numeric_limits<size_t>::max)() / 2 + 2, 2, none);
        } catch (const std::overflow_error&) {
            refused = true;
        }
        Check(refused, "an overflowing regression shape is refused before reshaping");
        if constexpr (sizeof(size_t) > sizeof(unsigned)) {
            refused = false;
            try {
                const auto rows = static_cast<size_t>((std::numeric_limits<unsigned>::max)()) + 1;
                sums.AddRegression(pair, pair, rows, 2, scaled);
            } catch (const std::overflow_error&) {
                refused = true;
            }
            Check(refused, "a regression scale repeat count cannot narrow to unsigned");
        }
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
    // Pads can contain invalid features or a finite value whose square overflows.
    // Real steps still contribute both their errors and their gradients.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const auto pred = Values({3, nan, 1e25f, -1, 2, 4}, {2, 3});
        const auto target = Values({1, 0, 0, 0, 0, inf}, {2, 3});
        const auto lengths = Lengths({1, 2}, 3);
        cyxwiz::MetricAccumulator sums;
        sums.AddMaskedRegression(pred, target, *lengths);
        const auto totals = sums.Read("test", "test");
        Check(totals.regression_values == 3 && Near(totals.Mae(), 5.0 / 3.0) && Near(totals.Rmse(), std::sqrt(3.0)),
              "invalid padded values do not contaminate the regression metrics");
        cyxwiz::MSELoss mean(cyxwiz::Reduction::Mean);
        Check(Near(MaskedLoss(mean, pred, target, lengths), 3.0), "masked MSE sums only real squared errors");
        const auto gradient = mean.Backward(pred, target);
        const auto* g = gradient.ReadData<float>();
        Check(Near(g[0], 4.0 / 3.0) && g[1] == 0 && g[2] == 0 && Near(g[3], -2.0 / 3.0) &&
                  Near(g[4], 4.0 / 3.0) && g[5] == 0,
              "masked MSE keeps the real gradients and zeros every padded gradient");
        cyxwiz::MSELoss per_element(cyxwiz::Reduction::None);
        per_element.SetSequenceLengths(lengths);
        const auto losses = per_element.Forward(pred, target);
        const auto* loss = losses.ReadData<float>();
        Check(loss[0] == 4 && loss[1] == 0 && loss[2] == 0 && loss[3] == 1 && loss[4] == 4 && loss[5] == 0,
              "unreduced MSE zeros even an overflowing padded square");
        Check(!std::isfinite(MaskedLoss(mean, pred, target, Lengths({2, 2}, 3))),
              "a NaN on a real step still reaches the loss");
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
