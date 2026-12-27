// Gradient Boosting's time-to-event objective against PyTorch and xgboost
// (TOFIX274 274.2b2). Two parts, on the host, from one fixture
// (computation_truth/fixtures/gradient_boosting_time_to_event.json, written by
// computation_truth/reference/generate_gradient_boosting_time_to_event_fixtures.py):
//  - CoxRowGradients: each row's g and h of the Breslow negative log partial
//    likelihood (summed over the events) at given margins, against torch
//    autograd in float64, within 1e-9: distinct and tied times, heavy
//    censoring, every row an event, large margins, one event. A constant added
//    to every margin (1000: exp overflows without the largest one taken out)
//    changes neither, and the g add up to 0;
//  - GradientBoostingTrainer::FitTimeToEvent: the whole fit against xgboost's
//    survival:cox (exact trees) on a table without tied times: the risks minus
//    their mean within 2e-5 (xgboost keeps g, h and its sums in float32), the
//    C-index within 1e-6 and the number of splits equal, for several depths,
//    learning rates, L2 and least leaf weights.

#include "oracle/oracle_header.h"

#include "../src/core/concordance_index.h"
#include "../src/core/cox_model.h"
#include "../src/core/node_executors/gradient_boosting_trainer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#ifndef CYXWIZ_GRADIENT_BOOSTING_TIME_TO_EVENT_FIXTURE
#error "CYXWIZ_GRADIENT_BOOSTING_TIME_TO_EVENT_FIXTURE must name gradient_boosting_time_to_event.json"
#endif

using namespace cyxwiz;

namespace {

constexpr double kGradientTolerance = 1e-9;
constexpr double kMarginTolerance = 2e-5;
constexpr double kConcordanceTolerance = 1e-6;

int g_failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

std::string Figure(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.3e", value);
    return text;
}

std::vector<double> Numbers(const nlohmann::json& list) { return list.get<std::vector<double>>(); }

// The largest difference between two lists: absolute, or relative to
// max(1, |reference|). Infinity when a value is not a finite number or the
// lists differ in length.
double Worst(const std::vector<double>& got, const std::vector<double>& want, bool relative) {
    if (got.size() != want.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
        const double difference = std::fabs(got[i] - want[i]);
        worst = std::max(worst, relative ? difference / std::max(1.0, std::fabs(want[i])) : difference);
    }
    return worst;
}

void CheckRowGradients(const nlohmann::json& cases) {
    for (const auto& c : cases) {
        const std::string label = c.at("label").get<std::string>();
        const std::vector<double> margins = Numbers(c.at("margin"));
        const std::vector<double> want_g = Numbers(c.at("g"));
        const std::vector<double> want_h = Numbers(c.at("h"));
        const CoxRowGradients cox(Numbers(c.at("time")), Numbers(c.at("event")));

        std::vector<double> g;
        std::vector<double> h;
        cox.At(margins, g, h);
        const double worst_g = Worst(g, want_g, true);
        const double worst_h = Worst(h, want_h, true);
        std::printf("row gradients, %s: %d rows, %d events, %d distinct times, worst g %s, worst h %s\n", label.c_str(),
                    static_cast<int>(margins.size()), c.at("events").get<int>(), c.at("distinct_times").get<int>(),
                    Figure(worst_g).c_str(), Figure(worst_h).c_str());
        Check(worst_g <= kGradientTolerance, "row gradients, " + label + ": g is off by " + Figure(worst_g));
        Check(worst_h <= kGradientTolerance, "row gradients, " + label + ": h is off by " + Figure(worst_h));
        Check(std::all_of(h.begin(), h.end(), [](double value) { return value >= 0.0; }),
              "row gradients, " + label + ": no h is below 0");
        const double total = std::accumulate(g.begin(), g.end(), 0.0);
        Check(std::fabs(total) <= kGradientTolerance, "row gradients, " + label + ": the g add up to " + Figure(total));

        // The same object at other margins: nothing is kept from the first call.
        std::vector<double> shifted = margins;
        for (double& margin : shifted) margin += 1000.0;
        std::vector<double> shifted_g;
        std::vector<double> shifted_h;
        cox.At(shifted, shifted_g, shifted_h);
        const double moved = std::max(Worst(shifted_g, g, true), Worst(shifted_h, h, true));
        Check(moved <= kGradientTolerance,
              "row gradients, " + label + ": a constant on every margin moves them by " + Figure(moved));
    }
}

void CheckBoosted(const nlohmann::json& cases) {
    for (const auto& c : cases) {
        const std::string label = c.at("label").get<std::string>();
        const auto features = c.at("features").get<std::vector<std::vector<double>>>();
        const std::vector<double> times = Numbers(c.at("time"));
        const std::vector<double> events = Numbers(c.at("event"));

        GradientBoostingTrainingOptions options;
        options.n_estimators = c.at("rounds").get<int>();
        options.max_depth = c.at("max_depth").get<int>();
        options.learning_rate = c.at("learning_rate").get<double>();
        options.l2 = c.at("l2").get<double>();
        options.min_child_weight = c.at("min_child_weight").get<double>();
        options.min_samples_split = 2;
        options.min_samples_leaf = 1;
        std::vector<std::string> names;
        for (size_t i = 0; i < features.front().size(); ++i) names.push_back("f" + std::to_string(i));

        const GradientBoostingModel model =
            GradientBoostingTrainer(options).FitTimeToEvent(features, times, events, names);
        Check(model.Objective() == GradientBoostingObjective::TimeToEvent &&
                  model.InitialScores() == std::vector<double>{0.0} &&
                  model.Trees().size() == static_cast<size_t>(options.n_estimators),
              "boosted, " + label + ": a time-to-event model that starts at 0, with its rounds");
        int splits = 0;
        for (const auto& round : model.Trees()) {
            Check(round.size() == 1, "boosted, " + label + ": one tree a round");
            for (const auto& tree : round)
                for (const auto& node : tree.Nodes()) splits += node.is_leaf ? 0 : 1;
        }

        const std::vector<double> risks = model.PredictNumbers(features);
        const double mean = std::accumulate(risks.begin(), risks.end(), 0.0) / static_cast<double>(risks.size());
        std::vector<double> centred = risks;
        for (double& value : centred) value -= mean;
        const double worst = Worst(centred, Numbers(c.at("margin_centred")), false);
        Check(worst <= kMarginTolerance, "boosted, " + label + ": a risk is off by " + Figure(worst));

        const auto concordance = ConcordanceIndex(times, events, risks);
        const double c_index = concordance.index.value_or(std::numeric_limits<double>::infinity());
        const double c_difference = std::fabs(c_index - c.at("c_index").get<double>());
        Check(c_difference <= kConcordanceTolerance, "boosted, " + label + ": the C-index is off by " + Figure(c_difference));
        const int want_splits = c.at("splits").get<int>();
        Check(splits == want_splits, "boosted, " + label + ": " + std::to_string(splits) + " splits, xgboost makes " +
                                         std::to_string(want_splits));
        std::printf("boosted, %s: %d rows, %d splits, worst risk %s, C-index %.6f (off by %s)\n", label.c_str(),
                    static_cast<int>(risks.size()), splits, Figure(worst).c_str(), c_index, Figure(c_difference).c_str());
    }
}

// Margins too far apart for a double: the second derivative cannot be worked
// out, and it must say so instead of reading 0 (each of the last two rows has
// 0.25 of its own).
void CheckMarginsTooFarApart() {
    const CoxRowGradients cox({1.0, 2.0, 3.0}, {1.0, 1.0, 1.0});
    std::vector<double> g;
    std::vector<double> h;
    cox.At({0.0, -300.0, -300.0}, g, h);
    Check(std::fabs(h[1] - 0.25) < 1e-9 && std::fabs(h[2] - 0.25) < 1e-9, "margins 300 apart: h is still right");
    for (const double gap : {360.0, 380.0, 800.0}) {
        cox.At({0.0, -gap, -gap}, g, h);
        Check(!std::isfinite(h[1]) && !std::isfinite(h[2]),
              "margins " + Figure(gap) + " apart: h is not a finite number, found " + Figure(h[1]) + " and " + Figure(h[2]));
    }
}

}  // namespace

int main() {
    cyxwiz::test::BeginHostOracleTest("test_gradient_boosting_time_to_event");
    try {
        std::ifstream in(CYXWIZ_GRADIENT_BOOSTING_TIME_TO_EVENT_FIXTURE);
        if (!in) {
            std::cerr << "FAIL: cannot open " << CYXWIZ_GRADIENT_BOOSTING_TIME_TO_EVENT_FIXTURE << "\n";
            return 1;
        }
        const nlohmann::json fixture = nlohmann::json::parse(in);
        std::printf("references: PyTorch %s, xgboost %s\n", fixture.at("torch").get<std::string>().c_str(),
                    fixture.at("xgboost").get<std::string>().c_str());
        Check(fixture.at("row_gradients").size() >= 7 && fixture.at("boosted").size() >= 5,
              "the fixture holds its cases");
        CheckRowGradients(fixture.at("row_gradients"));
        CheckMarginsTooFarApart();
        CheckBoosted(fixture.at("boosted"));
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    if (g_failures == 0) std::printf("test_gradient_boosting_time_to_event: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
