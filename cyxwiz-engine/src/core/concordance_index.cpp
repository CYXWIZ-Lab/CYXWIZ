#include "concordance_index.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <map>

namespace cyxwiz {

namespace {

// Counts of inserted rows by risk rank.
class Fenwick {
public:
    explicit Fenwick(size_t n) : tree_(n + 1, 0.0) {}
    void Add(size_t rank) {
        for (size_t i = rank + 1; i < tree_.size(); i += i & (~i + 1)) tree_[i] += 1.0;
    }
    // Inserted rows with a rank below `rank`.
    double Below(size_t rank) const {
        double total = 0.0;
        for (size_t i = rank; i > 0; i -= i & (~i + 1)) total += tree_[i];
        return total;
    }

private:
    std::vector<double> tree_;
};

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", value);
    return text;
}

}  // namespace

ConcordanceCounts CountConcordance(const std::vector<double>& times, const std::vector<double>& events,
                                   const std::vector<double>& risks) {
    const size_t n = times.size();
    if (events.size() != n || risks.size() != n)
        throw std::invalid_argument("the C-index needs one time, one event and one risk per row");
    ConcordanceCounts counts;
    if (n < 2) return counts;

    // Risk ranks (equal risks share a rank).
    std::vector<double> distinct(risks);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<size_t> rank(n);
    for (size_t i = 0; i < n; ++i)
        rank[i] = static_cast<size_t>(std::lower_bound(distinct.begin(), distinct.end(), risks[i]) - distinct.begin());

    // Latest time first. Each tie group: its censored rows join the counted
    // rows first (an event and a censored row at the same time are a pair,
    // the event the earlier), then its events are scored against every row
    // counted so far (all later rows, and the group's censored rows), then
    // its events join.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return times[a] > times[b]; });
    Fenwick counted(distinct.size());
    double inserted = 0.0;
    std::vector<double> equal_risk(distinct.size(), 0.0);  // counted rows per rank
    size_t start = 0;
    while (start < n) {
        size_t end = start;
        while (end < n && times[order[end]] == times[order[start]]) ++end;
        for (size_t k = start; k < end; ++k) {
            const size_t row = order[k];
            if (events[row] != 0.0) continue;
            counted.Add(rank[row]);
            equal_risk[rank[row]] += 1.0;
            inserted += 1.0;
        }
        for (size_t k = start; k < end; ++k) {
            const size_t row = order[k];
            if (events[row] == 0.0) continue;
            const double lower = counted.Below(rank[row]);  // later rows with a lower risk: right
            const double same = equal_risk[rank[row]];
            counts.concordant += lower;
            counts.tied += same;
            counts.comparable += inserted;
        }
        for (size_t k = start; k < end; ++k) {
            const size_t row = order[k];
            if (events[row] == 0.0) continue;
            counted.Add(rank[row]);
            equal_risk[rank[row]] += 1.0;
            inserted += 1.0;
        }
        start = end;
    }
    return counts;
}

ConcordanceResult ConcordanceIndex(const std::vector<double>& times, const std::vector<double>& events,
                                   const std::vector<double>& risks, const std::vector<std::string>& strata) {
    if (!strata.empty() && strata.size() != times.size())
        throw std::invalid_argument("the C-index strata need one label per row");
    for (const double risk : risks)
        if (!std::isfinite(risk)) throw std::invalid_argument("the C-index reads finite risks (a NaN or infinite risk)");
    ConcordanceResult result;
    result.rows = times.size();
    for (const double e : events) result.events += e != 0.0 ? 1 : 0;
    if (strata.empty()) {
        result.index = CountConcordance(times, events, risks).Index();
        return result;
    }
    result.stratified = true;
    // By name, so the order does not follow the rows' (shuffled) order.
    std::map<std::string, std::vector<size_t>> by_name;
    for (size_t i = 0; i < strata.size(); ++i) by_name[strata[i]].push_back(i);
    std::vector<std::vector<size_t>> members;
    for (auto& [name, rows] : by_name) {
        result.strata.push_back(StratumConcordance{name, 0, std::nullopt});
        members.push_back(std::move(rows));
    }
    double sum = 0.0;
    size_t scored = 0;
    for (size_t s = 0; s < members.size(); ++s) {
        std::vector<double> t, e, r;
        for (const size_t i : members[s]) {
            t.push_back(times[i]);
            e.push_back(events[i]);
            r.push_back(risks[i]);
        }
        result.strata[s].rows = members[s].size();
        result.strata[s].index = CountConcordance(t, e, r).Index();
        if (result.strata[s].index) {
            sum += *result.strata[s].index;
            ++scored;
        }
    }
    if (scored > 0) result.index = sum / static_cast<double>(scored);
    return result;
}

std::string DescribeConcordance(const ConcordanceResult& result) {
    if (!result.index) return "no comparable pairs";
    std::string text = Number(*result.index);
    if (!result.stratified) return text;
    std::string parts;
    for (const auto& stratum : result.strata)
        parts += (parts.empty() ? "" : ", ") + stratum.stratum + " " +
                 (stratum.index ? Number(*stratum.index) : std::string("none"));
    return text + " (" + parts + ")";
}

}  // namespace cyxwiz
