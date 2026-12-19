#pragma once

// Harrell's concordance index (C-index) of a time-to-event model (TOFIX269
// 269.1), exactly as lifelines computes concordance_index(T, -risk, E): the
// share of comparable pairs the model orders right.
//
// - A pair of rows is comparable when the one with the earlier time had the
//   event (e = 1). Equal times are comparable only when exactly one of the two
//   had the event; it counts as the earlier one.
// - The pair is concordant when the earlier row has the higher risk; a tie in
//   risk counts 0.5.
// - C = (concordant + 0.5 * tied) / comparable: 0.5 is chance, 1 a perfect
//   ranking. No comparable pair: no value (lifelines raises).
//
// O(n log n): rows by time, latest first, counted into a Fenwick tree over the
// risks' ranks. Pure host code.
//
// Stratified (a strata column): the C-index inside each stratum, then their
// plain mean; a stratum without a comparable pair is left out of the mean.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct ConcordanceCounts {
    double concordant = 0.0;
    double tied = 0.0;  // comparable pairs with equal risks
    double comparable = 0.0;

    // nullopt without a comparable pair.
    std::optional<double> Index() const {
        if (comparable <= 0.0) return std::nullopt;
        return (concordant + 0.5 * tied) / comparable;
    }
};

// times, events (0 / 1) and risks (higher = event expected sooner), one per row.
ConcordanceCounts CountConcordance(const std::vector<double>& times, const std::vector<double>& events,
                                   const std::vector<double>& risks);

struct StratumConcordance {
    std::string stratum;
    size_t rows = 0;
    std::optional<double> index;
};

struct ConcordanceResult {
    // The C-index: of every row, or the mean over the strata that have one.
    std::optional<double> index;
    size_t rows = 0;
    size_t events = 0;
    bool stratified = false;
    std::vector<StratumConcordance> strata;  // stratified: by name
};

// `strata` empty: every row together; else one label per row. Throws
// std::invalid_argument on a risk that is not finite (callers refuse those
// first: TimeToEventRowsProblem).
ConcordanceResult ConcordanceIndex(const std::vector<double>& times, const std::vector<double>& events,
                                   const std::vector<double>& risks, const std::vector<std::string>& strata = {});

// "0.643", "0.641 (A 0.652, B 0.630)", or "no comparable pairs".
std::string DescribeConcordance(const ConcordanceResult& result);

}  // namespace cyxwiz
