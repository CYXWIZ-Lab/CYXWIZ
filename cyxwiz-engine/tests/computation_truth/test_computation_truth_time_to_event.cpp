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
//   - FitCoxModel (core/cox_model.h, TOFIX269 269.2): lifelines'
//     CoxPHFitter(penalizer, l1_ratio=0) with Efron's ties, and Breslow's ties
//     against the same objective maximised in torch: coefficients, standard
//     errors, the penalised log-likelihood and each row's log partial hazard
//     within 1e-7 + 1e-6 |reference| (each row's log partial hazard within
//     1e-6 + 1e-6 |reference|), p-values within 1e-7 + 1e-6 p, the
//     C-index within 1e-12. lifelines stops when its Newton decrement falls
//     below its precision, which leaves a gradient near 1e-5: on a feature with
//     a standard deviation of 0.01 the coefficient (about 29) is then 1.2e-5 from
//     the optimum that a torch Newton on the same objective and this fit both
//     reach (checked 2026-12-19), so the scale is 1e-6, not 1e-7.
//     Distinct times (Efron = Breslow), tied times with features on scales
//     0.01 to 100, a penalizer, heavy censoring.
//   - FitCoxModel with an L1 share (TOFIX274 274.3): lifelines'
//     CoxPHFitter(penalizer, l1_ratio) on one table at four settings. The
//     coefficients lifelines leaves near 0 (it smooths the absolute value; the
//     fixture marks them) are exactly 0 here, with no standard error; the
//     others, their standard errors and the penalised log-likelihood within
//     the same 1e-7 + 1e-6 |reference|.
//
// Engine against itself: [B] and [B, 1] predictions give the same loss; a
// constant added to every log risk changes nothing; wrong shapes are refused;
// no comparable pair gives no C-index.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include "core/concordance_index.h"
#include "core/cox_loss.h"
#include "core/cox_model.h"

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
double g_worst_cox_model = 0.0;     // coefficients, standard errors, log-likelihood, risks
double g_worst_cox_p = 0.0;
double g_worst_cox_c_index = 0.0;
double g_worst_cox_l1 = 0.0;        // with an L1 share: coefficients, standard errors, log-likelihood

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

// Within 1e-7 + scale * |expected|, the worst difference kept.
bool Close(double actual, double expected, double scale, double& worst) {
    const double diff = std::abs(actual - expected);
    worst = (std::max)(worst, diff);
    return diff <= 1e-7 + scale * std::abs(expected);
}

void CheckCoxModelCases(const json& fixture) {
    for (const auto& c : fixture.at("cox_model")) {
        const std::string name = c.at("name").get<std::string>();
        const auto x = c.at("x").get<std::vector<std::vector<double>>>();
        const auto time = c.at("time").get<std::vector<double>>();
        const auto event = c.at("event").get<std::vector<double>>();
        cyxwiz::CoxFitOptions options;
        options.penalizer = c.at("penalizer").get<double>();
        Check(cyxwiz::ParseCoxTies(c.at("ties").get<std::string>(), options.ties), name + ": ties read");
        const cyxwiz::CoxFit fit = cyxwiz::FitCoxModel(x, time, event, options);
        Check(fit.success && fit.converged, name + ": the fit converges: " + fit.error);
        if (!fit.success) continue;
        const auto coef = c.at("coef").get<std::vector<double>>();
        const auto se = c.at("standard_error").get<std::vector<double>>();
        const auto p = c.at("p_value").get<std::vector<double>>();
        bool coef_ok = coef.size() == fit.coef.size(), se_ok = coef_ok, p_ok = coef_ok;
        for (size_t k = 0; coef_ok && k < coef.size(); ++k) {
            coef_ok = Close(fit.coef[k], coef[k], 1e-6, g_worst_cox_model) && coef_ok;
            se_ok = Close(fit.standard_error[k], se[k], 1e-6, g_worst_cox_model) && se_ok;
            p_ok = Close(fit.p_value[k], p[k], 1e-6, g_worst_cox_p) && p_ok;
        }
        Check(coef_ok, name + ": the coefficients are the reference's (" + c.at("oracle").get<std::string>() + ")");
        Check(se_ok, name + ": the standard errors are the reference's");
        Check(p_ok, name + ": the p-values are the reference's");
        Check(Close(fit.penalised_log_likelihood, c.at("penalised_log_likelihood").get<double>(), 1e-7, g_worst_cox_model),
              name + ": the penalised log partial likelihood is the reference's");
        const auto expected_risk = c.at("risk").get<std::vector<double>>();
        const std::vector<double> risk = cyxwiz::CoxLogPartialHazard(x, fit.coef, fit.mean);
        bool risk_ok = risk.size() == expected_risk.size();
        // A risk sums each coefficient's difference times the row's distance
        // from the mean: within 1e-6 + 1e-6 |reference|.
        for (size_t i = 0; risk_ok && i < risk.size(); ++i) {
            const double diff = std::abs(risk[i] - expected_risk[i]);
            g_worst_cox_model = (std::max)(g_worst_cox_model, diff);
            risk_ok = diff <= 1e-6 + 1e-6 * std::abs(expected_risk[i]);
        }
        Check(risk_ok, name + ": each row's log partial hazard is the reference's");
        const cyxwiz::ConcordanceResult concordance = cyxwiz::ConcordanceIndex(time, event, risk);
        const double c_diff = concordance.index ? std::abs(*concordance.index - c.at("c_index").get<double>()) : 1.0;
        g_worst_cox_c_index = (std::max)(g_worst_cox_c_index, c_diff);
        Check(c_diff <= 1e-12, name + ": the C-index of the fitted rows is the reference's");
    }
    // Efron and Breslow agree when no two events share a time.
    const auto& cases = fixture.at("cox_model");
    if (cases.size() >= 2) {
        cyxwiz::CoxFitOptions efron, breslow;
        breslow.ties = cyxwiz::CoxTies::Breslow;
        const auto x = cases[0].at("x").get<std::vector<std::vector<double>>>();
        const auto time = cases[0].at("time").get<std::vector<double>>();
        const auto event = cases[0].at("event").get<std::vector<double>>();
        const auto a = cyxwiz::FitCoxModel(x, time, event, efron);
        const auto b = cyxwiz::FitCoxModel(x, time, event, breslow);
        bool same = a.success && b.success;
        for (size_t k = 0; same && k < a.coef.size(); ++k) same = std::abs(a.coef[k] - b.coef[k]) < 1e-10;
        Check(same, "Efron and Breslow ties give the same fit without tied event times");
    }
}

// The Cox model with an L1 share against lifelines' elastic net: the same zero
// set (exact zeros here, values near 0 there), and the figures of the rest.
void CheckCoxL1Cases(const json& fixture) {
    const json& table = fixture.at("cox_model_l1");
    const auto x = table.at("x").get<std::vector<std::vector<double>>>();
    const auto time = table.at("time").get<std::vector<double>>();
    const auto event = table.at("event").get<std::vector<double>>();
    const std::string oracle = table.at("oracle").get<std::string>();
    for (const auto& c : table.at("cases")) {
        const std::string name = "L1 share, " + c.at("name").get<std::string>();
        cyxwiz::CoxFitOptions options;
        options.penalizer = c.at("penalizer").get<double>();
        options.l1_ratio = c.at("l1_ratio").get<double>();
        Check(cyxwiz::ParseCoxTies(table.at("ties").get<std::string>(), options.ties), name + ": ties read");
        const cyxwiz::CoxFit fit = cyxwiz::FitCoxModel(x, time, event, options);
        Check(fit.success && fit.converged, name + ": the fit converges: " + fit.error + fit.not_converged);
        if (!fit.success) continue;
        const auto coef = c.at("coef").get<std::vector<double>>();
        const auto se = c.at("standard_error").get<std::vector<double>>();
        const auto zero = c.at("zero").get<std::vector<bool>>();
        bool sized = coef.size() == fit.coef.size() && se.size() == coef.size() && zero.size() == coef.size();
        Check(sized, name + ": one reference figure per feature");
        if (!sized) continue;
        size_t zeros = 0;
        std::string zero_set_problem;
        bool coef_ok = true, se_ok = true;
        for (size_t k = 0; k < coef.size(); ++k) {
            const bool fit_zero = fit.coef[k] == 0.0;
            if (fit_zero != zero[k]) {
                zero_set_problem += " " + table.at("features")[k].get<std::string>() +
                                    (fit_zero ? " is 0 here, not there" : " is 0 there, not here");
                continue;
            }
            if (fit_zero) {
                ++zeros;
                se_ok = std::isnan(fit.standard_error[k]) && se_ok;
                continue;
            }
            coef_ok = Close(fit.coef[k], coef[k], 1e-6, g_worst_cox_l1) && coef_ok;
            se_ok = Close(fit.standard_error[k], se[k], 1e-6, g_worst_cox_l1) && se_ok;
        }
        Check(zero_set_problem.empty(), name + ": the coefficients at 0 are the reference's (" + oracle + "):" +
                                            zero_set_problem);
        Check(zeros == fit.zeroed.size(), name + ": the fit lists " + std::to_string(fit.zeroed.size()) +
                                              " zeroed coefficients, " + std::to_string(zeros) + " are 0");
        Check(coef_ok, name + ": the coefficients that are not 0 are the reference's");
        Check(se_ok, name + ": the standard errors are the reference's for the coefficients that are not 0, and "
                            "none for those at 0");
        Check(Close(fit.penalised_log_likelihood, c.at("penalised_log_likelihood").get<double>(), 1e-7, g_worst_cox_l1),
              name + ": the penalised log partial likelihood is the reference's");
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
        CheckCoxModelCases(fixture);
        CheckCoxL1Cases(fixture);
    }
    CheckEngineRules();
    char worst[320];
    std::snprintf(worst, sizeof(worst),
                  "worst difference: loss %.3g, gradient %.3g (PyTorch); C-index %.3g (lifelines); Cox model %.3g, "
                  "p-value %.3g, its C-index %.3g (lifelines / torch); Cox model with an L1 share %.3g (lifelines)",
                  g_worst_loss, g_worst_gradient, g_worst_c_index, g_worst_cox_model, g_worst_cox_p,
                  g_worst_cox_c_index, g_worst_cox_l1);
    std::cout << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "the Cox Loss, the C-index and the Cox model match their references" << std::endl;
    return 0;
}
