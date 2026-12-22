#include "time_to_event_explore.h"

#include "explore_presentation.h"
#include "explore_read.h"

#include <cyxwiz/statistical_tests.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>

namespace cyxwiz::tte {

namespace {

using explore_read::LabelExpr;
using explore_read::Labels;
using explore_read::NumberExpr;
using explore_read::Numbers;
using explore_read::Read;
using explore_read::Select;

std::string Count(int64_t n) { return explore_view::Number(static_cast<size_t>(std::max<int64_t>(0, n))); }

// "%.4g", for group bounds and S(t).
std::string Short(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.4g", v);
    return buf;
}

// Rounds up to 1, 2, 2.5 or 5 times a power of ten.
double NiceStep(double raw) {
    if (!(raw > 0.0) || !std::isfinite(raw)) return 1.0;
    const double power = std::pow(10.0, std::floor(std::log10(raw)));
    for (const double m : {1.0, 2.0, 2.5, 5.0, 10.0})
        if (raw <= m * power * (1.0 + 1e-12)) return m * power;
    return 10.0 * power;
}

// Two significant digits.
double Round2(double v) {
    if (!(v > 0.0) || !std::isfinite(v)) return v;
    const double power = std::pow(10.0, std::floor(std::log10(v)) - 1.0);
    return std::round(v / power) * power;
}

}  // namespace

// ---- Kaplan-Meier -----------------------------------------------------------

double KaplanMeierCurve::SurvivalAt(double t) const {
    const auto after = std::upper_bound(times.begin(), times.end(), t);
    if (after == times.begin()) return 1.0;
    return survival[static_cast<size_t>(after - times.begin()) - 1];
}

int64_t KaplanMeierCurve::AtRiskAt(double t) const {
    const auto at = std::lower_bound(times.begin(), times.end(), t);
    if (at == times.end()) return 0;
    return at_risk[static_cast<size_t>(at - times.begin())];
}

KaplanMeierCurve KaplanMeier(const std::vector<double>& times, const std::vector<double>& events) {
    KaplanMeierCurve curve;
    const size_t n = std::min(times.size(), events.size());
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return times[a] < times[b]; });
    curve.rows = static_cast<int64_t>(n);
    int64_t remaining = curve.rows;
    double s = 1.0;
    size_t i = 0;
    while (i < n) {
        const double t = times[order[i]];
        int64_t d = 0, c = 0;
        while (i < n && times[order[i]] == t) {
            if (events[order[i]] != 0.0) ++d;
            else ++c;
            ++i;
        }
        if (d > 0) s *= 1.0 - static_cast<double>(d) / static_cast<double>(remaining);
        curve.times.push_back(t);
        curve.survival.push_back(s);
        curve.at_risk.push_back(remaining);
        curve.events.push_back(d);
        curve.censored.push_back(c);
        curve.total_events += d;
        if (std::isnan(curve.median) && s <= 0.5) curve.median = t;
        remaining -= d + c;
    }
    return curve;
}

// ---- Log-rank -----------------------------------------------------------------

namespace {

// z' pinv(V) z for a symmetric m x m V, as lifelines' multivariate_logrank_test
// takes it (numpy's pinv): V = Q diag(w) Q' by cyclic Jacobi rotations, then
// the sum of (q_i . z)^2 / w_i over the eigenvalues above 1e-12 x the largest.
// numpy's default cutoff is 1e-15 x the largest singular value; 1e-12 is a
// deliberate, more robust choice: a group never at risk at an event time gives
// V an exactly zero row, which both leave out, while rounding noise (about
// 1e-16 x the largest) stays out here, where numpy could invert it.
double PseudoInverseForm(std::vector<double> a, const std::vector<double>& z, size_t m) {
    std::vector<double> q(m * m, 0.0);
    for (size_t i = 0; i < m; ++i) q[i * m + i] = 1.0;
    double total = 0.0;
    for (const double x : a) total += x * x;
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (size_t p = 0; p < m; ++p)
            for (size_t r = p + 1; r < m; ++r) off += a[p * m + r] * a[p * m + r];
        if (off <= 1e-32 * total) break;
        for (size_t p = 0; p < m; ++p) {
            for (size_t r = p + 1; r < m; ++r) {
                const double apr = a[p * m + r];
                if (apr == 0.0) continue;
                const double theta = (a[r * m + r] - a[p * m + p]) / (2.0 * apr);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (size_t k = 0; k < m; ++k) {  // A J
                    const double akp = a[k * m + p], akr = a[k * m + r];
                    a[k * m + p] = c * akp - s * akr;
                    a[k * m + r] = s * akp + c * akr;
                }
                for (size_t k = 0; k < m; ++k) {  // J' (A J)
                    const double apk = a[p * m + k], ark = a[r * m + k];
                    a[p * m + k] = c * apk - s * ark;
                    a[r * m + k] = s * apk + c * ark;
                }
                for (size_t k = 0; k < m; ++k) {  // Q J
                    const double qkp = q[k * m + p], qkr = q[k * m + r];
                    q[k * m + p] = c * qkp - s * qkr;
                    q[k * m + r] = s * qkp + c * qkr;
                }
            }
        }
    }
    double largest = 0.0;
    for (size_t i = 0; i < m; ++i) largest = std::max(largest, std::abs(a[i * m + i]));
    double form = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const double w = a[i * m + i];
        if (!(std::abs(w) > 1e-12 * largest)) continue;
        double proj = 0.0;
        for (size_t k = 0; k < m; ++k) proj += q[k * m + i] * z[k];
        form += proj * proj / w;
    }
    return form;
}

}  // namespace

LogRankResult LogRank(const std::vector<double>& times, const std::vector<double>& events,
                      const std::vector<int>& group, int groups) {
    LogRankResult r;
    const size_t n = std::min({times.size(), events.size(), group.size()});
    if (groups < 2) return r;
    const size_t k = static_cast<size_t>(groups);
    r.observed.assign(k, 0.0);
    r.expected.assign(k, 0.0);
    std::vector<double> at_risk(k, 0.0);
    for (size_t i = 0; i < n; ++i) at_risk[static_cast<size_t>(group[i])] += 1.0;
    std::vector<double> v(k * k, 0.0);

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return times[a] < times[b]; });
    std::vector<double> d(k), c(k);
    size_t i = 0;
    double total_events = 0.0;
    while (i < n) {
        const double t = times[order[i]];
        std::fill(d.begin(), d.end(), 0.0);
        std::fill(c.begin(), c.end(), 0.0);
        while (i < n && times[order[i]] == t) {
            const size_t g = static_cast<size_t>(group[order[i]]);
            (events[order[i]] != 0.0 ? d : c)[g] += 1.0;
            ++i;
        }
        const double total = std::accumulate(at_risk.begin(), at_risk.end(), 0.0);
        const double dead = std::accumulate(d.begin(), d.end(), 0.0);
        if (dead > 0.0 && total > 0.0) {
            total_events += dead;
            for (size_t g = 0; g < k; ++g) {
                r.observed[g] += d[g];
                r.expected[g] += at_risk[g] * dead / total;
            }
            if (total > 1.0) {
                const double factor = dead * (total - dead) / (total - 1.0);
                for (size_t g = 0; g < k; ++g)
                    for (size_t h = 0; h < k; ++h)
                        v[g * k + h] += factor * (at_risk[g] / total) * ((g == h ? 1.0 : 0.0) - at_risk[h] / total);
            }
        }
        for (size_t g = 0; g < k; ++g) at_risk[g] -= d[g] + c[g];
    }
    if (total_events <= 0.0) return r;

    // (O - E)' pinv(V) (O - E) over the first k - 1 groups, on k - 1 df, as
    // lifelines (a singular V, from a group never at risk at an event time,
    // is answered by the pseudo-inverse, not refused).
    const size_t m = k - 1;
    std::vector<double> a(m * m), z(m);
    for (size_t g = 0; g < m; ++g) {
        for (size_t h = 0; h < m; ++h) a[g * m + h] = v[g * k + h];
        z[g] = r.observed[g] - r.expected[g];
    }
    r.chi_square = std::max(0.0, PseudoInverseForm(std::move(a), z, m));
    r.df = static_cast<int>(m);
    r.p_value = StatisticalTests::ChiSquareSf(r.chi_square, static_cast<double>(m));
    r.computed = true;
    return r;
}

// ---- The Explore answer -------------------------------------------------------

std::vector<double> NiceTicks(double max_time) {
    const double step = NiceStep(max_time / 5.0);
    std::vector<double> ticks = {0.0};
    while (ticks.back() < max_time && ticks.size() < 12) ticks.push_back(ticks.back() + step);
    return ticks;
}

std::string FormatTime(double t) {
    if (std::isnan(t)) return "not reached";
    if (std::abs(t - std::round(t)) < 1e-9 && std::abs(t) < 1e15) {
        const double r = std::round(t);
        return r < 0 ? "-" + Count(static_cast<int64_t>(-r)) : Count(static_cast<int64_t>(r));
    }
    return Short(t);
}

TimeToEventAnswer RunTimeToEvent(const std::string& table, const TimeToEventRequest& req, const QueryRunner& run,
                                 const explore::MissingTexts& texts) {
    TimeToEventAnswer a;
    a.request = req;
    if (req.time.empty()) return a.error = "Pick the time column.", a;
    if (req.event.empty()) return a.error = "Pick the event column (1 = the event happened, 0 = censored).", a;
    if (req.time == req.event) return a.error = "Pick two different columns for the time and the event.", a;
    if (req.group == req.time || req.group == req.event)
        return a.error = "Compare the groups of another column than the time or the event.", a;
    const int quantiles = std::clamp(req.quantile_groups, 2, 10);

    std::vector<QueryParam> params;
    std::vector<std::string> exprs = {NumberExpr(req.time, texts, params, "t"), NumberExpr(req.event, texts, params, "e")};
    const bool grouped = !req.group.empty();
    if (grouped) {
        exprs.push_back(LabelExpr(req.group, texts, params, "g"));
        exprs.push_back(NumberExpr(req.group, texts, params, "gn"));
    }
    const Read read = Select(table, exprs, std::move(params), run, "Time to event: read the columns");
    if (!read.table) return a.error = read.error, a;
    a.rows = read.table->num_rows();
    const auto t = Numbers(*read.table, "t");
    const auto e = Numbers(*read.table, "e");
    std::vector<std::optional<std::string>> g;
    std::vector<std::optional<double>> gn;
    if (grouped) {
        g = Labels(*read.table, "g");
        gn = Numbers(*read.table, "gn");
    }

    // The rows used: a time, an event and (grouped) a group. A time not above
    // 0 or an event other than 0 / 1 is refused in words, as training does.
    std::vector<size_t> rows;
    int64_t bad_times = 0, bad_events = 0;
    std::map<double, int64_t> other_events;
    for (size_t i = 0; i < t.size() && i < e.size(); ++i) {
        if (!t[i] || !e[i] || (grouped && !g[i])) continue;
        if (!(*t[i] > 0.0)) ++bad_times;
        if (*e[i] != 0.0 && *e[i] != 1.0) {
            ++bad_events;
            if (other_events.size() < 8 || other_events.count(*e[i])) ++other_events[*e[i]];
        }
        rows.push_back(i);
    }
    if (bad_times > 0)
        return a.error = "The time column '" + req.time + "' has " + Count(bad_times) +
                         " row(s) that are not a number above 0 (a time to event is a positive duration).",
               a;
    if (bad_events > 0) {
        std::string values;
        for (const auto& [value, n] : other_events)
            values += (values.empty() ? "" : ", ") + Short(value) + " (" + Count(n) + (n == 1 ? " row)" : " rows)");
        return a.error = "The event column '" + req.event + "' holds values other than 0 and 1: " + values +
                         ". An event column takes 1 (the event happened) and 0 (censored).",
               a;
    }
    a.used = static_cast<int64_t>(rows.size());
    a.left_out = a.rows - a.used;
    if (rows.empty()) return a.error = "No row has both a time and an event" + std::string(grouped ? " and a group." : "."), a;

    // Groups: the distinct labels, numbers by value; a number column with too
    // many values is cut into quantile groups.
    std::vector<int> group_of(rows.size(), 0);
    std::vector<std::string> names;
    if (!grouped) {
        names.push_back("All rows");
    } else {
        bool numeric = true;
        for (const size_t i : rows) numeric = numeric && gn[i].has_value();
        std::map<std::string, size_t> distinct;
        for (const size_t i : rows) distinct.emplace(*g[i], 0);
        if (distinct.size() <= kMaxGroups) {
            std::vector<std::string> labels;
            for (const auto& [label, unused] : distinct) labels.push_back(label);
            if (numeric)
                std::stable_sort(labels.begin(), labels.end(), [](const std::string& x, const std::string& y) {
                    return std::strtod(x.c_str(), nullptr) < std::strtod(y.c_str(), nullptr);
                });
            for (size_t k = 0; k < labels.size(); ++k) {
                distinct[labels[k]] = k;
                names.push_back(req.group + " " + labels[k]);
            }
            for (size_t r = 0; r < rows.size(); ++r) group_of[r] = static_cast<int>(distinct[*g[rows[r]]]);
        } else if (numeric) {
            std::vector<double> values;
            for (const size_t i : rows) values.push_back(*gn[i]);
            std::vector<double> sorted(values);
            std::sort(sorted.begin(), sorted.end());
            // Upper bounds at the q-quantiles (the value at rank ceil(n k / q) - 1);
            // repeated bounds merge, so ties never split.
            std::vector<double> bounds;
            for (int k = 1; k < quantiles; ++k) {
                const size_t at = static_cast<size_t>(std::ceil(static_cast<double>(sorted.size()) * k / quantiles)) - 1;
                const double bound = sorted[std::min(at, sorted.size() - 1)];
                if (bounds.empty() || bound > bounds.back()) bounds.push_back(bound);
            }
            if (!bounds.empty() && bounds.back() >= sorted.back()) bounds.pop_back();
            const size_t count = bounds.size() + 1;
            std::vector<double> lo(count, INFINITY), hi(count, -INFINITY);
            for (size_t r = 0; r < rows.size(); ++r) {
                const size_t k = static_cast<size_t>(std::lower_bound(bounds.begin(), bounds.end(), values[r]) - bounds.begin());
                group_of[r] = static_cast<int>(k);
                lo[k] = std::min(lo[k], values[r]);
                hi[k] = std::max(hi[k], values[r]);
            }
            for (size_t k = 0; k < count; ++k)
                names.push_back(req.group + " " + std::to_string(k + 1) + " of " + std::to_string(count) + " (" +
                                Short(lo[k]) + " to " + Short(hi[k]) + ")");
            a.group_note = "'" + req.group + "' has " + Count(static_cast<int64_t>(distinct.size())) +
                           " values: cut into " + std::to_string(count) + " groups of about equal rows.";
        } else {
            return a.error = "'" + req.group + "' has " + Count(static_cast<int64_t>(distinct.size())) +
                             " values; compare by a column with at most " + std::to_string(kMaxGroups) +
                             " values (a number column is cut into groups).",
                   a;
        }
    }

    // One curve per group, then the log-rank test.
    std::vector<double> all_t, all_e;
    for (const size_t i : rows) {
        all_t.push_back(*t[i]);
        all_e.push_back(*e[i]);
        a.events += *e[i] != 0.0 ? 1 : 0;
        a.max_time = std::max(a.max_time, *t[i]);
    }
    a.ticks = NiceTicks(a.max_time);
    if (!req.survival_times.empty()) {
        for (const double s : req.survival_times)
            if (std::isfinite(s) && s >= 0.0 && a.survival_times.size() < kMaxSurvivalTimes) a.survival_times.push_back(s);
    }
    if (a.survival_times.empty())
        a.survival_times = {Round2(a.max_time * 0.25), Round2(a.max_time * 0.5), Round2(a.max_time * 0.75)};
    for (size_t k = 0; k < names.size(); ++k) {
        std::vector<double> gt, ge;
        for (size_t r = 0; r < rows.size(); ++r)
            if (group_of[r] == static_cast<int>(k)) {
                gt.push_back(all_t[r]);
                ge.push_back(all_e[r]);
            }
        GroupCurve curve;
        curve.name = names[k];
        curve.curve = KaplanMeier(gt, ge);
        for (const double tick : a.ticks) curve.at_risk_at_ticks.push_back(curve.curve.AtRiskAt(tick));
        for (const double s : a.survival_times) curve.survival_at_times.push_back(curve.curve.SurvivalAt(s));
        a.groups.push_back(std::move(curve));
    }
    if (names.size() >= 2) a.log_rank = LogRank(all_t, all_e, group_of, static_cast<int>(names.size()));
    return a;
}

std::string HoverLine(const TimeToEventAnswer& answer, double t) {
    std::string line = answer.request.time + " " + FormatTime(t) + ":";
    bool first = true;
    for (const auto& g : answer.groups) {
        line += std::string(first ? " " : " \xC2\xB7 ") + g.name + " S = " + Short(g.curve.SurvivalAt(t)) + " (" +
                Count(g.curve.AtRiskAt(t)) + " at risk)";
        first = false;
    }
    return line;
}

LogRankWords DescribeLogRank(const TimeToEventAnswer& answer) {
    LogRankWords w;
    if (answer.groups.size() < 2) {
        w.statistic = "One group: nothing to compare";
        w.p = "Pick a column to compare groups.";
        return w;
    }
    const LogRankResult& r = answer.log_rank;
    if (!r.computed) {
        w.statistic = "Not computed";
        w.p = answer.events == 0 ? "No row had the event." : "The groups share no rows at risk at an event time.";
        return w;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chi-square = %.2f on %d df", r.chi_square, r.df);
    w.statistic = buf;
    if (r.p_value < 0.0001) {
        w.p = "p < 0.0001";
    } else {
        std::snprintf(buf, sizeof(buf), "p = %.4f", r.p_value);
        w.p = buf;
    }
    w.verdict = r.p_value < 0.05 ? "The groups differ (p < 0.05)." : "No clear difference between the groups (p >= 0.05).";
    return w;
}

}  // namespace cyxwiz::tte
