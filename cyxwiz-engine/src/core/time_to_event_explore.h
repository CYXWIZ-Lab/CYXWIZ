#pragma once

// The answer behind Data Studio's Explore tab Time to event (TOFIX269 269.3,
// approved mockup "Explore time to event view"): a time column, an event
// column (1 = the event happened, 0 = censored) and an optional column that
// splits the rows into groups. Kaplan-Meier curves per group, each group's
// median time to event, number at risk and share without the event at chosen
// times, and the log-rank test between the groups. Time to event is also
// called survival analysis.
//
// The columns are read through a QueryRunner (explore_read.h), so a table kept
// on disk works the same way. Pure host maths, checked against lifelines
// (KaplanMeierFitter, multivariate_logrank_test).

#include "data_explore.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::tte {

// ---- Kaplan-Meier -----------------------------------------------------------

// The product-limit estimate of one group. One entry per distinct time at
// which a row had the event or was censored, ascending; S(t) is the share of
// rows without the event yet just after t (1 before the first time).
struct KaplanMeierCurve {
    std::vector<double> times;
    std::vector<double> survival;
    std::vector<int64_t> at_risk;   // rows with a time >= times[i] (before the time's events)
    std::vector<int64_t> events;    // events at times[i]
    std::vector<int64_t> censored;  // censored rows at times[i]
    int64_t rows = 0;
    int64_t total_events = 0;
    // The first time at which S(t) <= 0.5 (lifelines' median_survival_time_);
    // NaN when S never falls to 0.5 ("not reached").
    double median = NAN;

    double SurvivalAt(double t) const;  // the step function at t
    int64_t AtRiskAt(double t) const;   // rows with a time >= t
};

// One time (> 0) and one event (0 / 1) per row.
KaplanMeierCurve KaplanMeier(const std::vector<double>& times, const std::vector<double>& events);

// ---- Log-rank -----------------------------------------------------------------

// The log-rank test that the groups share one survival curve: at each event
// time the events of each group against those expected from its rows at risk,
// with the hypergeometric variance; chi-square = (O - E)' pinv(V) (O - E) over
// all but the last group, on groups - 1 degrees of freedom (lifelines'
// multivariate_logrank_test: a group never at risk at an event time makes V
// singular, and the pseudo-inverse leaves it out).
struct LogRankResult {
    bool computed = false;
    double chi_square = NAN;
    int df = 0;
    double p_value = NAN;
    std::vector<double> observed;  // events per group
    std::vector<double> expected;  // expected events per group
};

// `group` holds each row's group, 0 .. groups - 1. Not computed for fewer than
// two groups or when no event happened.
LogRankResult LogRank(const std::vector<double>& times, const std::vector<double>& events,
                      const std::vector<int>& group, int groups);

// ---- The Explore answer -------------------------------------------------------

inline constexpr size_t kMaxGroups = 12;      // a text column with more values is refused
inline constexpr size_t kMaxSurvivalTimes = 3;

struct TimeToEventRequest {
    std::string time;    // the time column
    std::string event;   // the event column
    std::string group;   // empty: every row together
    // A number column with more than kMaxGroups values is cut into this many
    // groups of about equal rows (Preferences > Studio), 2 to 10.
    int quantile_groups = 4;
    // The times S(t) is given at (up to kMaxSurvivalTimes); empty: a quarter,
    // half and three quarters of the longest time, rounded.
    std::vector<double> survival_times;
};

struct GroupCurve {
    std::string name;   // "<group column> <value>", or "All rows"
    KaplanMeierCurve curve;
    std::vector<int64_t> at_risk_at_ticks;     // one per TimeToEventAnswer::ticks
    std::vector<double> survival_at_times;     // one per TimeToEventAnswer::survival_times
};

struct TimeToEventAnswer {
    std::string error;
    bool ok() const { return error.empty(); }
    TimeToEventRequest request;
    int64_t rows = 0;      // rows in the table
    int64_t used = 0;      // rows with a time, an event (and a group)
    int64_t left_out = 0;  // rows missing the time, the event or the group
    int64_t events = 0;
    std::vector<GroupCurve> groups;
    LogRankResult log_rank;
    std::string group_note;               // how a number column was cut, when it was
    double max_time = 0.0;
    std::vector<double> ticks;            // number-at-risk times and the axis: 0 to past the longest time, rounded
    std::vector<double> survival_times;   // the times S(t) is given at
};

TimeToEventAnswer RunTimeToEvent(const std::string& table, const TimeToEventRequest& request, const QueryRunner& run,
                                 const explore::MissingTexts& texts);

// Rounded times for the axis and the number at risk: 0, then steps of a round
// size (1, 2, 2.5 or 5 times a power of ten, about a fifth of `max_time`) up to
// the first at or past `max_time`.
std::vector<double> NiceTicks(double max_time);

// "duration 600: group A S = 0.826 (412 at risk) · group B S = 0.701 (380 at
// risk)": the hover line at time `t`.
std::string HoverLine(const TimeToEventAnswer& answer, double t);

// "chi-square = 89.17 on 2 df", "p < 0.0001" / "p = 0.2858", and the verdict
// sentence; with fewer than two groups or no test, what is missing instead
// (and no verdict).
struct LogRankWords {
    std::string statistic;
    std::string p;
    std::string verdict;
};
LogRankWords DescribeLogRank(const TimeToEventAnswer& answer);

// "1,540" / "12.5"; "not reached" for NaN.
std::string FormatTime(double t);

}  // namespace cyxwiz::tte
