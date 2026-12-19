// Time-to-event (TOFIX269 269.1): the Cox Loss on the device and Harrell's
// C-index on the host.
//
// Against PyTorch and lifelines (fixtures/time_to_event_pytorch_lifelines.json,
// reference/generate_time_to_event_fixtures.py):
//   - CoxLoss (core/cox_loss.h): the Breslow negative partial log-likelihood,
//     mean over the batch's events, and its gradient, against torch's
//     [B, B]-mask logsumexp and autograd in float64, within 2e-5 + 2e-4 |torch|
//     (Float32 on the device); its mean denominator is the event count,
//     exactly. Distinct and tied times, one event, every row an event, no
//     event (0 and a zero gradient), log risks near 90 (exp overflows Float32
//     without a shift), log risks spread over 160 and over 600 (one shift for
//     the batch would underflow the late rows' risk sets to 0: loss inf, NaN
//     gradient), log risks near 1000, one row, 600 rows.
//   - ConcordanceIndex (core/concordance_index.h): lifelines'
//     concordance_index(T, -risk, E) within 1e-12: tied times and risks, heavy
//     censoring, equal risks, an event and a censored row at one time, two
//     strata (the plain mean of each stratum's C-index), a stratum without a
//     comparable pair (left out), 3000 rows.
//
// Engine against itself: [B] and [B, 1] predictions give the same loss; a
// constant added to every log risk changes nothing; wrong shapes are refused;
// no comparable pair gives no C-index.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include "core/concordance_index.h"
#include "core/cox_loss.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

int g_failures = 0;
double g_worst_loss = 0.0;
double g_worst_gradient = 0.0;
double g_worst_c_index = 0.0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << message << std::endl;
    }
}

std::vector<float> Host(const cyxwiz::Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

cyxwiz::Tensor Floats(const std::vector<double>& values, std::vector<size_t> shape) {
    std::vector<float> narrow;
    narrow.reserve(values.size());
    for (const double value : values) narrow.push_back(static_cast<float>(value));
    return cyxwiz::Tensor(std::move(shape), narrow.data(), cyxwiz::DataType::Float32);
}

// [B, 2]: time, event per row.
cyxwiz::Tensor Targets(const std::vector<double>& time, const std::vector<double>& event) {
    std::vector<double> pairs;
    for (size_t i = 0; i < time.size(); ++i) {
        pairs.push_back(time[i]);
        pairs.push_back(event[i]);
    }
    return Floats(pairs, {time.size(), 2});
}

bool Near(double actual, double expected, double& worst) {
    const double diff = std::abs(actual - expected);
    worst = (std::max)(worst, diff);
    return diff <= 2e-5 + 2e-4 * std::abs(expected);
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "time_to_event_pytorch_lifelines.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_TIME_TO_EVENT_FIXTURE);
}

void CheckCoxCases(const json& fixture) {
    for (const auto& c : fixture.at("cox_loss")) {
        const std::string name = c.at("name").get<std::string>();
        const auto time = c.at("time").get<std::vector<double>>();
        const auto event = c.at("event").get<std::vector<double>>();
        const auto eta = c.at("eta").get<std::vector<double>>();
        const auto expected_gradient = c.at("gradient").get<std::vector<double>>();
        const size_t rows = eta.size();
        const cyxwiz::Tensor predictions = Floats(eta, {rows, 1});
        const cyxwiz::Tensor targets = Targets(time, event);
        cyxwiz::CoxLoss loss;
        const cyxwiz::Tensor value = loss.Forward(predictions, targets);
        Check(value.NumElements() == 1 && Near(Host(value)[0], c.at("loss").get<double>(), g_worst_loss),
              name + ": the loss is PyTorch's");
        const cyxwiz::Tensor* denominator = loss.GetLastMeanReductionDenominator();
        Check(denominator && Host(*denominator)[0] == static_cast<float>(c.at("events").get<double>()),
              name + ": the mean divides by the event count");
        const cyxwiz::Tensor gradient = loss.Backward(predictions, targets);
        bool same = gradient.Shape() == predictions.Shape();
        const auto got = same ? Host(gradient) : std::vector<float>{};
        for (size_t i = 0; same && i < rows; ++i) same = Near(got[i], expected_gradient[i], g_worst_gradient);
        Check(same, name + ": the gradient is PyTorch's autograd");
        if (c.at("events").get<double>() == 0.0) {
            bool zero = true;
            for (const float g : got) zero = zero && g == 0.0f;
            Check(Host(value)[0] == 0.0f && zero, name + ": a batch with no event gives exactly 0 and a zero gradient");
        }
        // [B] predictions read the same; a shift of every log risk changes nothing.
        cyxwiz::CoxLoss flat;
        Check(Near(Host(flat.Forward(Floats(eta, {rows}), targets))[0], Host(value)[0], g_worst_loss),
              name + ": [B] predictions give the [B, 1] loss");
        if (rows <= 40) {
            std::vector<double> shifted(eta);
            for (double& v : shifted) v += 3.0;
            cyxwiz::CoxLoss moved;
            Check(Near(Host(moved.Forward(Floats(shifted, {rows, 1}), targets))[0], Host(value)[0], g_worst_loss),
                  name + ": a constant added to every log risk changes nothing");
        }
    }
}

void CheckConcordanceCases(const json& fixture) {
    for (const auto& c : fixture.at("concordance")) {
        const std::string name = c.at("name").get<std::string>();
        const auto time = c.at("time").get<std::vector<double>>();
        const auto event = c.at("event").get<std::vector<double>>();
        const auto risk = c.at("risk").get<std::vector<double>>();
        std::vector<std::string> strata;
        if (c.contains("strata")) strata = c.at("strata").get<std::vector<std::string>>();
        const cyxwiz::ConcordanceResult result = cyxwiz::ConcordanceIndex(time, event, risk, strata);
        const double expected = c.at("c_index").get<double>();
        const double diff = result.index ? std::abs(*result.index - expected) : 1.0;
        g_worst_c_index = (std::max)(g_worst_c_index, diff);
        Check(result.index && diff <= 1e-12, name + ": the C-index is lifelines'");
        if (!strata.empty()) {
            for (const auto& stratum : result.strata) {
                const auto& per = c.at("per_stratum").at(stratum.stratum);
                if (per.is_null()) {
                    Check(!stratum.index, name + ": stratum " + stratum.stratum + " has no comparable pair");
                } else {
                    Check(stratum.index && std::abs(*stratum.index - per.get<double>()) <= 1e-12,
                          name + ": stratum " + stratum.stratum + " is lifelines'");
                }
            }
        }
    }
}

void CheckEngineRules() {
    cyxwiz::CoxLoss loss;
    bool refused = false;
    try {
        loss.Forward(Floats({0.1, 0.2}, {2, 1}), Floats({1.0, 2.0}, {2, 1}));
    } catch (const std::runtime_error&) {
        refused = true;
    }
    Check(refused, "a target without the event column is refused");
    refused = false;
    try {
        loss.Forward(Floats({0.1, 0.2, 0.3, 0.4}, {2, 2}), Targets({1.0, 2.0}, {1.0, 0.0}));
    } catch (const std::runtime_error&) {
        refused = true;
    }
    Check(refused, "two values per row are refused (the model gives one log risk)");

    const cyxwiz::ConcordanceResult none = cyxwiz::ConcordanceIndex({1.0, 2.0}, {0.0, 0.0}, {0.5, 0.1});
    Check(!none.index && cyxwiz::DescribeConcordance(none) == "no comparable pairs",
          "rows without an event give no C-index");
    const cyxwiz::ConcordanceResult perfect = cyxwiz::ConcordanceIndex({1.0, 2.0, 3.0}, {1.0, 1.0, 0.0}, {3.0, 2.0, 1.0});
    Check(perfect.index && *perfect.index == 1.0, "the earlier event riskier every time: C = 1");
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_time_to_event")) return 1;
    const auto path = FixturePath(argv[0]);
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (in) {
        const json fixture = json::parse(in);
        CheckCoxCases(fixture);
        CheckConcordanceCases(fixture);
    }
    CheckEngineRules();
    char worst[128];
    std::snprintf(worst, sizeof(worst), "worst difference: loss %.3g, gradient %.3g (PyTorch); C-index %.3g (lifelines)",
                  g_worst_loss, g_worst_gradient, g_worst_c_index);
    std::cout << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "the Cox Loss and the C-index match their references" << std::endl;
    return 0;
}
