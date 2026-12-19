// Data Studio's Explore tab Time to event (TOFIX269 269.3): Kaplan-Meier and
// the log-rank test against lifelines (fixtures/time_to_event_pytorch_lifelines.json,
// reference/generate_time_to_event_fixtures.py: KaplanMeierFitter's survival,
// number at risk, events, censored rows and median, within 1e-12;
// multivariate_logrank_test's chi-square within 1e-9 and p-value within
// 1e-9 + 1e-6 p), then the Explore answer read through a query: rows missing
// the time, the event or the group left out, an event other than 0 / 1 and a
// time not above 0 refused in words, groups in value order with their names,
// a number column with many values cut into groups of about equal rows, a
// text column with too many values refused, number at risk at the ticks,
// S(t) at the chosen times, the hover line and the log-rank words.

#include "../src/core/session_query_engine.h"
#include "../src/core/time_to_event_explore.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

double g_worst_km = 0.0;
double g_worst_chi = 0.0;
double g_worst_p = 0.0;

fs::path FixturePath(const char* argv0) {
    const auto beside = fs::path(argv0).parent_path() / "computation_truth_fixtures" / "time_to_event_pytorch_lifelines.json";
    if (fs::exists(beside)) return beside;
    return fs::path(CYXWIZ_TIME_TO_EVENT_FIXTURE);
}

void CheckKaplanMeier(const json& fixture) {
    for (const auto& c : fixture.at("kaplan_meier")) {
        const std::string name = c.at("name").get<std::string>();
        const auto curve = tte::KaplanMeier(c.at("time").get<std::vector<double>>(), c.at("event").get<std::vector<double>>());
        const auto times = c.at("times").get<std::vector<double>>();
        const auto survival = c.at("survival").get<std::vector<double>>();
        const auto at_risk = c.at("at_risk").get<std::vector<int64_t>>();
        const auto events = c.at("events").get<std::vector<int64_t>>();
        const auto censored = c.at("censored").get<std::vector<int64_t>>();
        Check(curve.times.size() == times.size(), name + ": one step per observed time");
        for (size_t i = 0; i < times.size(); ++i) {
            const double diff = std::abs(curve.survival[i] - survival[i]);
            g_worst_km = std::max(g_worst_km, diff);
            Check(curve.times[i] == times[i] && diff <= 1e-12, name + ": S(t) is lifelines' at " + std::to_string(times[i]));
            Check(curve.at_risk[i] == at_risk[i] && curve.events[i] == events[i] && curve.censored[i] == censored[i],
                  name + ": at risk, events and censored are lifelines' event table");
        }
        if (c.at("median").is_null()) {
            Check(std::isnan(curve.median), name + ": the median is not reached");
        } else {
            Check(curve.median == c.at("median").get<double>(), name + ": the median is lifelines'");
        }
    }
}

void CheckLogRank(const json& fixture) {
    for (const auto& c : fixture.at("log_rank")) {
        const std::string name = c.at("name").get<std::string>();
        const auto r = tte::LogRank(c.at("time").get<std::vector<double>>(), c.at("event").get<std::vector<double>>(),
                                    c.at("group").get<std::vector<int>>(), c.at("groups").get<int>());
        const double chi = c.at("chi_square").get<double>(), p = c.at("p_value").get<double>();
        Check(r.computed && r.df == c.at("df").get<int>(), name + ": computed on lifelines' degrees of freedom");
        g_worst_chi = std::max(g_worst_chi, std::abs(r.chi_square - chi));
        g_worst_p = std::max(g_worst_p, std::abs(r.p_value - p));
        Check(std::abs(r.chi_square - chi) <= 1e-9 * (1.0 + chi), name + ": the chi-square is lifelines'");
        Check(std::abs(r.p_value - p) <= 1e-9 + 1e-6 * p, name + ": the p-value is lifelines'");
    }
}

// 40 rows: t 1..40 (row 3 missing), e alternating (row 5 missing), g "A" / "B"
// / "C" by row % 3 (row 8 missing), x 0.5 * row (40 values), many "v<row>".
std::shared_ptr<arrow::Table> Table(double event_code) {
    arrow::DoubleBuilder tb, eb, xb;
    arrow::StringBuilder gb, mb;
    for (int i = 0; i < 40; ++i) {
        if (i == 3) (void)tb.AppendNull();
        else (void)tb.Append(1.0 + i + (i % 4 == 0 ? 0.0 : 0.5));
        if (i == 5) (void)eb.AppendNull();
        else (void)eb.Append(i == 11 ? event_code : (i % 2 == 0 ? 1.0 : 0.0));
        if (i == 8) (void)gb.AppendNull();
        else (void)gb.Append(i % 3 == 0 ? "C" : i % 3 == 1 ? "A" : "B");
        (void)xb.Append(0.5 * i);
        (void)mb.Append("v" + std::to_string(i));
    }
    std::shared_ptr<arrow::Array> t, e, g, x, m;
    (void)tb.Finish(&t);
    (void)eb.Finish(&e);
    (void)gb.Finish(&g);
    (void)xb.Finish(&x);
    (void)mb.Finish(&m);
    return arrow::Table::Make(arrow::schema({arrow::field("t", arrow::float64()), arrow::field("e", arrow::float64()),
                                             arrow::field("g", arrow::utf8()), arrow::field("x", arrow::float64()),
                                             arrow::field("m", arrow::utf8())}),
                              {t, e, g, x, m});
}

void CheckAnswer(const fs::path& root) {
    SessionQueryEngine engine((root / "tte").string());
    std::string error;
    Check(engine.AttachArrow("t1", 1, Table(1.0), &error), "attach: " + error);
    Check(engine.AttachArrow("t2", 2, Table(2.0), &error), "attach: " + error);
    const QueryRunner run = [&](const QueryRequest& r) { return engine.Run(r); };

    tte::TimeToEventRequest all;
    all.time = "t";
    all.event = "e";
    auto a = tte::RunTimeToEvent("t1", all, run, {});
    Check(a.ok(), "every row: " + a.error);
    Check(a.rows == 40 && a.used == 38 && a.left_out == 2, "rows missing the time or the event are left out");
    Check(a.groups.size() == 1 && a.groups[0].name == "All rows" && a.groups[0].curve.rows == 38, "one group of every row");
    Check(!a.log_rank.computed && tte::DescribeLogRank(a).statistic == "One group: nothing to compare",
          "one group: no log-rank test");
    Check(a.ticks == std::vector<double>({0.0, 10.0, 20.0, 30.0, 40.0, 50.0}) && a.max_time == 40.5,
          "round ticks from 0 to past the longest time");
    Check(a.survival_times.size() == 3 && a.survival_times[1] == 20.0, "S(t) by default at a quarter, half, three quarters");
    Check(a.groups[0].at_risk_at_ticks[0] == 38, "every row is at risk at 0");
    Check(std::abs(a.groups[0].survival_at_times[1] - a.groups[0].curve.SurvivalAt(20.0)) < 1e-15, "S(t) read off the curve");

    tte::TimeToEventRequest by = all;
    by.group = "g";
    by.survival_times = {5.0, 10.0};
    a = tte::RunTimeToEvent("t1", by, run, {});
    Check(a.ok(), "by g: " + a.error);
    Check(a.left_out == 3 && a.groups.size() == 3 && a.groups[0].name == "g A" && a.groups[2].name == "g C",
          "groups by value, named by the column; rows without a group left out");
    Check(a.log_rank.computed && a.log_rank.df == 2 && std::isfinite(a.log_rank.p_value), "log-rank on 2 df");
    Check(a.survival_times == std::vector<double>({5.0, 10.0}) && a.groups[0].survival_at_times.size() == 2,
          "S(t) at the chosen times");
    const auto words = tte::DescribeLogRank(a);
    Check(words.statistic.rfind("chi-square = ", 0) == 0 && words.statistic.find("on 2 df") != std::string::npos &&
              words.p.rfind("p ", 0) == 0 && !words.verdict.empty(),
          "log-rank words: " + words.statistic + " / " + words.p);
    const std::string hover = tte::HoverLine(a, 10.0);
    Check(hover.rfind("t 10: g A S = ", 0) == 0 && hover.find("at risk)") != std::string::npos, "hover line: " + hover);

    // The log-rank of the answer is LogRank on the rows used.
    std::vector<double> times, events;
    std::vector<int> groups;
    const auto table = Table(1.0);
    for (int i = 0; i < 40; ++i) {
        if (i == 3 || i == 5 || i == 8) continue;
        times.push_back(1.0 + i + (i % 4 == 0 ? 0.0 : 0.5));
        events.push_back(i == 11 ? 1.0 : (i % 2 == 0 ? 1.0 : 0.0));
        groups.push_back(i % 3 == 0 ? 2 : i % 3 == 1 ? 0 : 1);
    }
    const auto direct = tte::LogRank(times, events, groups, 3);
    Check(std::abs(direct.chi_square - a.log_rank.chi_square) < 1e-12, "the answer's log-rank is LogRank on its rows");

    // A number column with 40 values: cut into 4 groups of about equal rows.
    tte::TimeToEventRequest cut = all;
    cut.group = "x";
    a = tte::RunTimeToEvent("t1", cut, run, {});
    Check(a.ok() && a.groups.size() == 4 && !a.group_note.empty() && a.groups[0].name.rfind("x 1 of 4 (", 0) == 0,
          "a number column is cut into quantile groups: " + (a.ok() ? a.groups[0].name : a.error));
    int64_t total = 0;
    for (const auto& g : a.groups) total += g.curve.rows;
    Check(total == a.used, "every row used is in one group");
    cut.quantile_groups = 2;
    a = tte::RunTimeToEvent("t1", cut, run, {});
    Check(a.ok() && a.groups.size() == 2, "the quantile group count is the request's");

    tte::TimeToEventRequest text = all;
    text.group = "m";
    a = tte::RunTimeToEvent("t1", text, run, {});
    Check(!a.ok() && a.error.find("at most 12") != std::string::npos, "a text column with 40 values is refused: " + a.error);

    a = tte::RunTimeToEvent("t2", all, run, {});
    Check(!a.ok() && a.error.find("other than 0 and 1: 2 (1 row)") != std::string::npos,
          "an event coded 2 is refused in words: " + a.error);
    tte::TimeToEventRequest same = all;
    same.event = "t";
    Check(!tte::RunTimeToEvent("t1", same, run, {}).ok(), "the time and the event must differ");
    Check(tte::FormatTime(NAN) == "not reached" && tte::FormatTime(1540.0) == "1,540" && tte::FormatTime(12.5) == "12.5",
          "times in words");
}

}  // namespace

int main(int, char** argv) {
    const auto path = FixturePath(argv[0]);
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    const json fixture = json::parse(in);
    CheckKaplanMeier(fixture);
    CheckLogRank(fixture);
    const fs::path root = fs::temp_directory_path() / "cyxwiz_time_to_event_explore";
    fs::create_directories(root);
    CheckAnswer(root);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("worst difference: Kaplan-Meier S(t) %.3g; log-rank chi-square %.3g, p-value %.3g (lifelines)\n", g_worst_km,
                g_worst_chi, g_worst_p);
    std::cout << "time-to-event explore tests passed\n";
    return 0;
}
