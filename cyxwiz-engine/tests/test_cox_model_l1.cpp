// The Cox Model's L1 share (TOFIX274 274.3): FitCoxModel with l1_ratio above
// 0 maximises
//     ll(b) - n penalizer (0.5 (1 - l1_ratio) ||b||^2 + l1_ratio ||b||_1)
// on the standardised features, by proximal Newton steps. Checked here
// against the test's own reference, written from the definition:
//  - the log partial likelihood and its gradient (Efron and Breslow), O(n^2);
//  - optimality (KKT) to 1e-8 over L1 shares 0.3, 0.7, 1 and penalizers
//    0.01, 0.05, 0.2, both ties, on tables with and without tied times;
//  - an independent solver (proximal gradient with backtracking) on a small
//    table: the coefficients within 1e-6 and the same zero set;
//  - exact zeros (bitwise 0.0, hazard ratio 1, no standard error, z or
//    p-value, listed in `zeroed`), every coefficient 0 just above the
//    penalizer max |g(0)| / (n l1_ratio) and not all just below;
//  - an L1 share of 0 is the fit with the setting left at its default, bit
//    for bit, sets nothing to 0 and meets the L2 optimality condition (that
//    this is the fit of before the setting existed is not shown here: the
//    lifelines cases of test_computation_truth_time_to_event pin it);
//  - the standard errors are those of the non-zero set (the test's numeric
//    Hessian of the smooth part, restricted to it);
//  - CoxLogPartialHazard: a row with no value in a zeroed or left-out feature
//    keeps its risk, one with no value in a used feature has none.

#include "../src/core/cox_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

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

// ------------------------------------------------------------ the tables --

struct Table {
    std::string name;
    std::vector<std::vector<double>> x;
    std::vector<double> times;
    std::vector<double> events;
};

// Rows made by a fixed linear congruential generator (no std distributions,
// so every platform draws the same table). Each feature leans on the one
// before it (mild correlation) and sits on its own scale; the times follow a
// proportional hazards model with the coefficients `beta` (0: no effect) and
// are censored by a follow-up time. `tie_step` > 0 rounds the times up to a
// grid of that step, so many events share a time.
Table MakeTable(const std::string& name, uint32_t seed, size_t rows, const std::vector<double>& beta, double tie_step) {
    static const double kScales[] = {1.0, 3.0, 0.5, 2.0, 10.0, 1.5, 0.2, 4.0};
    static const double kOffsets[] = {0.0, 5.0, -1.0, 2.0, 100.0, 0.0, 0.3, -7.0};
    uint32_t state = seed;
    auto uniform = [&state]() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<double>(state) + 0.5) / 4294967296.0;
    };
    Table table;
    table.name = name;
    const size_t width = beta.size();
    for (size_t i = 0; i < rows; ++i) {
        std::vector<double> row(width);
        double eta = 0.0, previous = 0.0;
        for (size_t k = 0; k < width; ++k) {
            const double u = uniform() * 2.0 - 1.0 + 0.4 * previous;
            previous = u;
            eta += beta[k] * u;
            row[k] = u * kScales[k % 8] + kOffsets[k % 8];
        }
        const double time = -std::log(uniform()) / (0.1 * std::exp(eta));
        const double follow_up = 4.0 + 16.0 * uniform();
        double shown = (std::min)(time, follow_up);
        if (tie_step > 0.0) shown = std::ceil(shown / tie_step) * tie_step;
        table.x.push_back(row);
        table.times.push_back(shown);
        table.events.push_back(time <= follow_up ? 1.0 : 0.0);
    }
    return table;
}

// ------------------------------------------------- the test's own reference --

// Each feature standardised over the rows: (x - mean) / sd, sd with n - 1.
struct Standard {
    std::vector<double> mean, sd;
    std::vector<std::vector<double>> z;
};

Standard Standardise(const Table& table) {
    Standard s;
    const size_t n = table.x.size(), d = table.x.front().size();
    s.mean.assign(d, 0.0);
    s.sd.assign(d, 0.0);
    for (size_t k = 0; k < d; ++k) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += table.x[i][k];
        s.mean[k] = sum / static_cast<double>(n);
        double squares = 0.0;
        for (size_t i = 0; i < n; ++i) squares += (table.x[i][k] - s.mean[k]) * (table.x[i][k] - s.mean[k]);
        s.sd[k] = std::sqrt(squares / static_cast<double>(n - 1));
    }
    s.z.assign(n, std::vector<double>(d, 0.0));
    for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < d; ++k) s.z[i][k] = (table.x[i][k] - s.mean[k]) / s.sd[k];
    return s;
}

struct Reference {
    double ll = 0.0;
    std::vector<double> gradient;
};

// The log partial likelihood and its gradient at the standardised b, straight
// from the definition: at each distinct event time, the m tied events against
// every row still at risk (time >= the event time). Efron: the l-th of the m
// tied events sees the tied rows' risks scaled by 1 - l / m; Breslow: all of
// them. The log risks are shifted by their largest so exp never overflows.
Reference LogPartialLikelihood(const Standard& s, const Table& table, const std::vector<double>& b, cyxwiz::CoxTies ties) {
    const size_t n = s.z.size(), d = b.size();
    std::vector<double> eta(n, 0.0);
    double shift = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < d; ++k) eta[i] += s.z[i][k] * b[k];
        shift = (std::max)(shift, eta[i]);
    }
    std::vector<double> event_times;
    for (size_t i = 0; i < n; ++i)
        if (table.events[i] != 0.0) event_times.push_back(table.times[i]);
    std::sort(event_times.begin(), event_times.end());
    event_times.erase(std::unique(event_times.begin(), event_times.end()), event_times.end());

    Reference r;
    r.gradient.assign(d, 0.0);
    for (const double when : event_times) {
        double risk = 0.0, tied = 0.0, tied_eta = 0.0;
        std::vector<double> risk_z(d, 0.0), tied_z(d, 0.0), tied_sum(d, 0.0);
        size_t m = 0;
        for (size_t j = 0; j < n; ++j) {
            if (!(table.times[j] >= when)) continue;
            const double w = std::exp(eta[j] - shift);
            risk += w;
            for (size_t k = 0; k < d; ++k) risk_z[k] += w * s.z[j][k];
            if (table.times[j] == when && table.events[j] != 0.0) {
                ++m;
                tied += w;
                tied_eta += eta[j];
                for (size_t k = 0; k < d; ++k) {
                    tied_z[k] += w * s.z[j][k];
                    tied_sum[k] += s.z[j][k];
                }
            }
        }
        r.ll += tied_eta;
        for (size_t k = 0; k < d; ++k) r.gradient[k] += tied_sum[k];
        for (size_t l = 0; l < m; ++l) {
            const double f = ties == cyxwiz::CoxTies::Efron ? static_cast<double>(l) / static_cast<double>(m) : 0.0;
            const double denominator = risk - f * tied;
            r.ll -= std::log(denominator) + shift;
            for (size_t k = 0; k < d; ++k) r.gradient[k] -= (risk_z[k] - f * tied_z[k]) / denominator;
        }
    }
    return r;
}

// The gradient of the smooth part ll(b) - 0.5 ridge ||b||^2.
std::vector<double> SmoothGradient(const Standard& s, const Table& table, const std::vector<double>& b,
                                   cyxwiz::CoxTies ties, double ridge) {
    std::vector<double> g = LogPartialLikelihood(s, table, b, ties).gradient;
    for (size_t k = 0; k < g.size(); ++k) g[k] -= ridge * b[k];
    return g;
}

// The fit's standardised coefficients, b_k = coef_k * sd_k.
std::vector<double> StandardisedOf(const cyxwiz::CoxFit& fit, const Standard& s) {
    std::vector<double> b(fit.coef.size(), 0.0);
    for (size_t k = 0; k < b.size(); ++k) b[k] = fit.coef[k] * s.sd[k];
    return b;
}

double PenaltyRidge(const Table& table, double penalizer, double l1_ratio) {
    return static_cast<double>(table.x.size()) * penalizer * (1.0 - l1_ratio);
}

double PenaltyLasso(const Table& table, double penalizer, double l1_ratio) {
    return static_cast<double>(table.x.size()) * penalizer * l1_ratio;
}

// The optimality conditions of the penalised objective at b: for b_k != 0,
// g_k - lasso sign(b_k) = 0 (g the smooth part's gradient); for b_k == 0,
// |g_k| <= lasso. "" when they hold within 1e-8 (relative to max(1, lasso)),
// else the worst feature in words.
std::string KktProblem(const std::vector<double>& g, const std::vector<double>& b, double lasso) {
    const double scale = (std::max)(1.0, lasso);
    std::string problem;
    double worst = 0.0;
    for (size_t k = 0; k < b.size(); ++k) {
        if (b[k] != 0.0) {
            const double residual = g[k] - lasso * (b[k] > 0.0 ? 1.0 : -1.0);
            if (!(std::abs(residual) <= 1e-8 * scale) && !(std::abs(residual) <= worst)) {
                worst = std::abs(residual);
                problem = "feature " + std::to_string(k) + " (b " + Figure(b[k]) + ") has g - lasso sign(b) = " +
                          Figure(residual) + ", expected 0 within " + Figure(1e-8 * scale);
            }
        } else if (!(std::abs(g[k]) <= lasso * (1.0 + 1e-8))) {
            const double over = std::abs(g[k]) - lasso;
            if (!(over <= worst)) {
                worst = over;
                problem = "feature " + std::to_string(k) + " is 0 but |g| = " + Figure(std::abs(g[k])) +
                          " exceeds lasso " + Figure(lasso);
            }
        }
    }
    return problem;
}

double Shrink(double value, double by) {
    return value > by ? value - by : value < -by ? value + by : 0.0;
}

// The independent solver: proximal gradient descent on
//   F(b) = -ll(b) + 0.5 ridge ||b||^2 + lasso ||b||_1,
// each step b+ = Shrink(b - step grad, step lasso), the step halved until the
// smooth part lies under its quadratic bound. Stops once no coordinate moves
// by 1e-12 (`reached`) or after a million steps.
std::vector<double> ProximalGradient(const Standard& s, const Table& table, cyxwiz::CoxTies ties, double ridge,
                                     double lasso, int& steps, bool& reached) {
    const size_t d = s.mean.size();
    auto smooth = [&](const std::vector<double>& v, std::vector<double>* gradient) {
        const Reference r = LogPartialLikelihood(s, table, v, ties);
        double squares = 0.0;
        for (const double value : v) squares += value * value;
        if (gradient) {
            gradient->assign(d, 0.0);
            for (size_t k = 0; k < d; ++k) (*gradient)[k] = -(r.gradient[k] - ridge * v[k]);
        }
        return -r.ll + 0.5 * ridge * squares;
    };
    std::vector<double> b(d, 0.0), gradient, next(d);
    double step = 1.0;
    reached = false;
    for (steps = 0; steps < 1000000 && !reached; ++steps) {
        const double here = smooth(b, &gradient);
        double moved = 0.0;
        for (;;) {
            double linear = 0.0, squares = 0.0;
            moved = 0.0;
            for (size_t k = 0; k < d; ++k) {
                next[k] = Shrink(b[k] - step * gradient[k], step * lasso);
                const double change = next[k] - b[k];
                linear += gradient[k] * change;
                squares += change * change;
                moved = (std::max)(moved, std::abs(change));
            }
            const double there = smooth(next, nullptr);
            if (there <= here + linear + squares / (2.0 * step) + 1e-14 * (1.0 + std::abs(here)) || step < 1e-20) break;
            step *= 0.5;
        }
        b = next;
        reached = moved < 1e-12;
    }
    return b;
}

// The inverse of the symmetric positive definite m x m matrix `a` (row-major)
// by Gauss-Jordan elimination with partial pivoting; false when singular.
bool Invert(std::vector<double> a, size_t m, std::vector<double>& inverse) {
    inverse.assign(m * m, 0.0);
    for (size_t i = 0; i < m; ++i) inverse[i * m + i] = 1.0;
    for (size_t c = 0; c < m; ++c) {
        size_t pivot = c;
        for (size_t r = c + 1; r < m; ++r)
            if (std::abs(a[r * m + c]) > std::abs(a[pivot * m + c])) pivot = r;
        if (!(std::abs(a[pivot * m + c]) > 0.0)) return false;
        for (size_t k = 0; k < m; ++k) {
            std::swap(a[c * m + k], a[pivot * m + k]);
            std::swap(inverse[c * m + k], inverse[pivot * m + k]);
        }
        const double diagonal = a[c * m + c];
        for (size_t k = 0; k < m; ++k) {
            a[c * m + k] /= diagonal;
            inverse[c * m + k] /= diagonal;
        }
        for (size_t r = 0; r < m; ++r) {
            if (r == c) continue;
            const double factor = a[r * m + c];
            for (size_t k = 0; k < m; ++k) {
                a[r * m + k] -= factor * a[c * m + k];
                inverse[r * m + k] -= factor * inverse[c * m + k];
            }
        }
    }
    return true;
}

bool IsZeroed(const cyxwiz::CoxFit& fit, size_t k) {
    return std::find(fit.zeroed.begin(), fit.zeroed.end(), k) != fit.zeroed.end();
}

bool BitwiseZero(double value) {
    const double zero = 0.0;
    return std::memcmp(&value, &zero, sizeof(double)) == 0;
}

cyxwiz::CoxFit Fit(const Table& table, double penalizer, double l1_ratio, cyxwiz::CoxTies ties) {
    cyxwiz::CoxFitOptions options;
    options.penalizer = penalizer;
    options.l1_ratio = l1_ratio;
    options.ties = ties;
    return cyxwiz::FitCoxModel(table.x, table.times, table.events, options);
}

std::string Describe(const Table& table, double penalizer, double l1_ratio, cyxwiz::CoxTies ties) {
    return table.name + ", penalizer " + Figure(penalizer) + ", L1 share " + Figure(l1_ratio) + ", " +
           cyxwiz::CoxTiesName(ties);
}

// --------------------------------------------------------------- the checks --

// 3. Optimality: the fit meets the KKT conditions to 1e-8.
void CheckOptimality(const std::vector<Table>& tables) {
    for (const Table& table : tables) {
        const Standard s = Standardise(table);
        for (const cyxwiz::CoxTies ties : {cyxwiz::CoxTies::Efron, cyxwiz::CoxTies::Breslow}) {
            for (const double l1_ratio : {0.3, 0.7, 1.0}) {
                for (const double penalizer : {0.01, 0.05, 0.2}) {
                    const std::string what = Describe(table, penalizer, l1_ratio, ties);
                    const cyxwiz::CoxFit fit = Fit(table, penalizer, l1_ratio, ties);
                    Check(fit.success && fit.converged,
                          what + ": expected a converged fit, found " +
                              (fit.success ? "not converged: " + fit.not_converged : "refused: " + fit.error));
                    if (!fit.success) continue;
                    const std::vector<double> b = StandardisedOf(fit, s);
                    const std::vector<double> g =
                        SmoothGradient(s, table, b, ties, PenaltyRidge(table, penalizer, l1_ratio));
                    const std::string problem = KktProblem(g, b, PenaltyLasso(table, penalizer, l1_ratio));
                    Check(problem.empty(), what + ": optimality: " + problem + " (" + std::to_string(fit.zeroed.size()) +
                                               " coefficients 0, " + std::to_string(fit.iterations) + " iterations)");
                }
            }
        }
    }
}

// The penalizer above which every coefficient is 0: max_k |g_k(0)| / (n l1_ratio).
double ZeroingPenalizer(const Table& table, const Standard& s, double l1_ratio, cyxwiz::CoxTies ties) {
    const std::vector<double> g = LogPartialLikelihood(s, table, std::vector<double>(s.mean.size(), 0.0), ties).gradient;
    double largest = 0.0;
    for (const double v : g) largest = (std::max)(largest, std::abs(v));
    return largest / (static_cast<double>(table.x.size()) * l1_ratio);
}

// A penalizer that leaves some coefficients 0 and others not: the first of
// these shares of the zeroing penalizer that does. False when none does;
// `tried` then gives the zero count of each.
bool FindPartialZeros(const Table& table, const Standard& s, double l1_ratio, cyxwiz::CoxTies ties, double& penalizer,
                      cyxwiz::CoxFit& fit, std::string& tried) {
    const double top = ZeroingPenalizer(table, s, l1_ratio, ties);
    const size_t d = s.mean.size();
    for (const double share : {0.5, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9}) {
        penalizer = top * share;
        fit = Fit(table, penalizer, l1_ratio, ties);
        tried += " " + Figure(share) + ": " + (fit.success ? std::to_string(fit.zeroed.size()) : std::string("refused"));
        if (fit.success && !fit.zeroed.empty() && fit.zeroed.size() < d) return true;
    }
    return false;
}

// 4. An independent solver on a small table: the same coefficients within
// 1e-6, the same zero set (some but not all coefficients 0).
void CheckIndependentSolver(const Table& table) {
    const Standard s = Standardise(table);
    const double l1_ratio = 0.7;
    const cyxwiz::CoxTies ties = cyxwiz::CoxTies::Efron;
    double penalizer = 0.0;
    cyxwiz::CoxFit fit;
    std::string tried;
    const bool found = FindPartialZeros(table, s, l1_ratio, ties, penalizer, fit, tried);
    Check(found, table.name + ": expected a penalizer below the zeroing one to set some but not all coefficients to "
                              "0; the zero counts by share of it:" + tried);
    if (!found) return;
    const std::string what = Describe(table, penalizer, l1_ratio, ties);
    Check(fit.converged, what + ": expected a converged fit, found " + fit.not_converged);
    int steps = 0;
    bool reached = false;
    const std::vector<double> reference =
        ProximalGradient(s, table, ties, PenaltyRidge(table, penalizer, l1_ratio), PenaltyLasso(table, penalizer, l1_ratio),
                         steps, reached);
    Check(reached, what + ": the proximal gradient reference did not settle in " + std::to_string(steps) + " steps");
    double worst = 0.0;
    std::string zeros_fit, zeros_reference;
    bool same_zeros = true;
    for (size_t k = 0; k < reference.size(); ++k) {
        worst = (std::max)(worst, std::abs(fit.coef[k] - reference[k] / s.sd[k]));
        const bool fit_zero = IsZeroed(fit, k), reference_zero = reference[k] == 0.0;
        same_zeros = same_zeros && fit_zero == reference_zero;
        if (fit_zero) zeros_fit += " " + std::to_string(k);
        if (reference_zero) zeros_reference += " " + std::to_string(k);
    }
    Check(worst <= 1e-6, what + ": the coefficients differ from the proximal gradient reference by up to " +
                             Figure(worst) + ", expected 1e-6 at most (" + std::to_string(steps) + " reference steps)");
    Check(same_zeros, what + ": the zero sets differ: the fit's {" + zeros_fit + " }, the reference's {" +
                          zeros_reference + " }");
}

// 5. Exact zeros, and 7. the standard errors of the non-zero set; the
// penalizer of the fit with some (not all) zeros it checks is given back in
// `with_zeros_penalizer` for 8 (0 when it found none).
void CheckExactZerosAndStandardErrors(const Table& table, double& with_zeros_penalizer) {
    const Standard s = Standardise(table);
    const double l1_ratio = 0.7;
    const cyxwiz::CoxTies ties = cyxwiz::CoxTies::Efron;
    const size_t d = s.mean.size();
    const double top = ZeroingPenalizer(table, s, l1_ratio, ties);

    // Just above the threshold every coefficient is 0, and the fit succeeds.
    const cyxwiz::CoxFit above = Fit(table, top * (1.0 + 1e-6), l1_ratio, ties);
    bool all_zero = above.success && above.zeroed.size() == d;
    for (size_t k = 0; above.success && k < d; ++k)
        all_zero = all_zero && BitwiseZero(above.coef[k]) && above.hazard_ratio[k] == 1.0 &&
                   std::isnan(above.standard_error[k]);
    Check(all_zero, Describe(table, top * (1.0 + 1e-6), l1_ratio, ties) +
                        ": just above max |g(0)| / (n l1_ratio) = " + Figure(top) +
                        ", expected every coefficient exactly 0 and a fit; found " +
                        (above.success ? std::to_string(above.zeroed.size()) + " of " + std::to_string(d) + " zero"
                                       : "refused: " + above.error));
    // Just below, at least one is not 0.
    const cyxwiz::CoxFit below = Fit(table, top * (1.0 - 1e-6), l1_ratio, ties);
    Check(below.success && below.zeroed.size() < d,
          Describe(table, top * (1.0 - 1e-6), l1_ratio, ties) +
              ": just below the threshold, expected at least one coefficient other than 0; found " +
              (below.success ? std::to_string(below.zeroed.size()) + " of " + std::to_string(d) + " zero"
                             : "refused: " + below.error));

    // A fit with some coefficients 0 and others not.
    cyxwiz::CoxFit fit;
    double penalizer = 0.0;
    std::string tried;
    const bool found = FindPartialZeros(table, s, l1_ratio, ties, penalizer, fit, tried);
    Check(found, table.name + ": expected a penalizer below the threshold to set some but not all coefficients to 0; "
                              "the zero counts by share of the threshold:" + tried);
    if (!found) return;
    const std::string what = Describe(table, penalizer, l1_ratio, ties);
    with_zeros_penalizer = penalizer;

    // 5. The zeros are exact and read as a left-out feature's do; `zeroed`
    // lists exactly the coefficients that are 0.
    for (size_t k = 0; k < d; ++k) {
        const bool zero = IsZeroed(fit, k);
        Check(zero == (fit.coef[k] == 0.0), what + ": feature " + std::to_string(k) + " is " +
                                                (zero ? "listed in zeroed" : "not listed in zeroed") +
                                                " but its coefficient is " + Figure(fit.coef[k]));
        if (!zero) continue;
        Check(BitwiseZero(fit.coef[k]) && fit.hazard_ratio[k] == 1.0 && std::isnan(fit.standard_error[k]) &&
                  std::isnan(fit.z[k]) && std::isnan(fit.p_value[k]),
              what + ": feature " + std::to_string(k) + " set to 0: expected coefficient bitwise 0.0, hazard ratio 1 "
                                                        "and NaN standard error, z and p-value; found coefficient " +
                  Figure(fit.coef[k]) + ", hazard ratio " + Figure(fit.hazard_ratio[k]) + ", standard error " +
                  Figure(fit.standard_error[k]));
    }
    Check(fit.left_out.empty(), what + ": no feature of this table is constant, yet " +
                                    std::to_string(fit.left_out.size()) + " were left out");

    // 7. The standard errors: the root of the diagonal of the inverse of the
    // negative Hessian of the smooth part, restricted to the non-zero set,
    // the Hessian by central differences of the reference gradient.
    const std::vector<double> b = StandardisedOf(fit, s);
    const double ridge = PenaltyRidge(table, penalizer, l1_ratio);
    std::vector<size_t> used;
    for (size_t k = 0; k < d; ++k)
        if (b[k] != 0.0) used.push_back(k);
    const size_t m = used.size();
    std::vector<double> negative(m * m, 0.0);
    const double h = 1e-5;
    for (size_t c = 0; c < m; ++c) {
        std::vector<double> up(b), down(b);
        up[used[c]] += h;
        down[used[c]] -= h;
        const std::vector<double> g_up = SmoothGradient(s, table, up, ties, ridge);
        const std::vector<double> g_down = SmoothGradient(s, table, down, ties, ridge);
        for (size_t r = 0; r < m; ++r) negative[r * m + c] = -(g_up[used[r]] - g_down[used[r]]) / (2.0 * h);
    }
    for (size_t r = 0; r < m; ++r)
        for (size_t c = r + 1; c < m; ++c) {
            const double mean = 0.5 * (negative[r * m + c] + negative[c * m + r]);
            negative[r * m + c] = negative[c * m + r] = mean;
        }
    std::vector<double> inverse;
    const bool inverted = Invert(negative, m, inverse);
    Check(inverted, what + ": the test's numeric Hessian of the non-zero set is singular");
    for (size_t r = 0; inverted && r < m; ++r) {
        const size_t k = used[r];
        const double expected = std::sqrt(inverse[r * m + r]) / s.sd[k];
        const double given = fit.standard_error[k];
        Check(std::abs(given - expected) <= 1e-5 * expected,
              what + ": feature " + std::to_string(k) + "'s standard error is " + Figure(given) + ", expected " +
                  Figure(expected) + " (the non-zero set's numeric Hessian) within 1e-5 relative");
    }
}

// 6. L1 share 0 is the L2 fit: bitwise the same as the field left at its
// default, and g - ridge b = 0 to 1e-8.
void CheckL1ShareZero(const Table& table) {
    const Standard s = Standardise(table);
    const double penalizer = 0.05;
    for (const cyxwiz::CoxTies ties : {cyxwiz::CoxTies::Efron, cyxwiz::CoxTies::Breslow}) {
        const std::string what = Describe(table, penalizer, 0.0, ties);
        cyxwiz::CoxFitOptions plain;
        plain.penalizer = penalizer;
        plain.ties = ties;
        const cyxwiz::CoxFit by_default = cyxwiz::FitCoxModel(table.x, table.times, table.events, plain);
        const cyxwiz::CoxFit zero = Fit(table, penalizer, 0.0, ties);
        bool same = by_default.success && zero.success && by_default.coef.size() == zero.coef.size() &&
                    by_default.iterations == zero.iterations;
        for (size_t k = 0; same && k < zero.coef.size(); ++k)
            same = std::memcmp(&by_default.coef[k], &zero.coef[k], sizeof(double)) == 0 &&
                   std::memcmp(&by_default.standard_error[k], &zero.standard_error[k], sizeof(double)) == 0;
        Check(same, what + ": expected the same coefficients and standard errors, bit for bit, as the L1 share left "
                           "at its default; found a difference (" + by_default.error + zero.error + ")");
        Check(zero.success && zero.zeroed.empty(), what + ": the L2 fit sets " + std::to_string(zero.zeroed.size()) +
                                                       " coefficients to 0, expected none");
        if (!zero.success) continue;
        const std::vector<double> b = StandardisedOf(zero, s);
        const std::string problem = KktProblem(SmoothGradient(s, table, b, ties, PenaltyRidge(table, penalizer, 0.0)), b, 0.0);
        Check(problem.empty(), what + ": the L2 fit's optimality (g - ridge b = 0): " + problem);
    }
}

// 8. A feature whose coefficient is 0 adds nothing to a row's risk.
void CheckLogPartialHazard(const Table& table, double with_zeros_penalizer) {
    // By hand: the middle coefficient is 0.
    const std::vector<double> coef = {0.5, 0.0, -0.3}, mean = {0.0, 1.0, 2.0};
    const std::vector<std::vector<double>> rows = {{1.0, NAN, 3.0}, {NAN, 1.0, 3.0}, {1.0, 7.0, 3.0}};
    const std::vector<double> risk = cyxwiz::CoxLogPartialHazard(rows, coef, mean);
    Check(risk.size() == 3 && std::abs(risk[0] - 0.2) < 1e-15 && std::isnan(risk[1]) && std::abs(risk[2] - 0.2) < 1e-15,
          "CoxLogPartialHazard by hand: expected 0.2, NaN, 0.2; found " +
              (risk.size() == 3 ? Figure(risk[0]) + ", " + Figure(risk[1]) + ", " + Figure(risk[2])
                                : std::to_string(risk.size()) + " risks"));

    // On a fit with a constant (left-out) feature and features the L1 part
    // set to 0.
    if (with_zeros_penalizer <= 0.0) return;
    Table with_constant = table;
    for (auto& row : with_constant.x) row.push_back(1.0);
    const size_t constant = with_constant.x.front().size() - 1;
    const cyxwiz::CoxFit fit = Fit(with_constant, with_zeros_penalizer, 0.7, cyxwiz::CoxTies::Efron);
    const std::string what = Describe(with_constant, with_zeros_penalizer, 0.7, cyxwiz::CoxTies::Efron);
    Check(fit.success && fit.left_out.size() == 1 && fit.left_out.front() == constant && !fit.zeroed.empty(),
          what + ": expected the constant feature left out and some coefficients 0; found " +
              (fit.success ? std::to_string(fit.left_out.size()) + " left out, " + std::to_string(fit.zeroed.size()) +
                                 " zero"
                           : "refused: " + fit.error));
    if (!fit.success || fit.zeroed.empty()) return;
    for (const size_t k : fit.zeroed)
        Check(std::find(fit.left_out.begin(), fit.left_out.end(), k) == fit.left_out.end(),
              what + ": feature " + std::to_string(k) + " is both left out and set to 0");
    size_t used = 0;
    while (used < constant && (fit.coef[used] == 0.0)) ++used;
    const std::vector<double> original = with_constant.x.front();
    std::vector<std::vector<double>> probe = {original, original, original, original};
    probe[1][constant] = NAN;             // no value in the left-out feature
    probe[2][fit.zeroed.front()] = NAN;   // no value in a feature set to 0
    probe[3][used] = NAN;                 // no value in a used feature
    const std::vector<double> probed = cyxwiz::CoxLogPartialHazard(probe, fit.coef, fit.mean);
    Check(probed.size() == 4 && std::isfinite(probed[0]) && probed[1] == probed[0] && probed[2] == probed[0] &&
              std::isnan(probed[3]),
          what + ": expected the row's risk unchanged with no value in the left-out feature " +
              std::to_string(constant) + " or the zeroed feature " + std::to_string(fit.zeroed.front()) +
              ", and no risk with no value in the used feature " + std::to_string(used) + "; found " +
              (probed.size() == 4 ? Figure(probed[0]) + ", " + Figure(probed[1]) + ", " + Figure(probed[2]) + ", " +
                                        Figure(probed[3])
                                  : std::to_string(probed.size()) + " risks"));
}

// The L1 share is checked like the penalizer: 0 to 1, a number.
void CheckRefusals(const Table& table) {
    for (const double bad : {-0.1, 1.5, static_cast<double>(NAN), static_cast<double>(INFINITY)}) {
        const cyxwiz::CoxFit fit = Fit(table, 0.1, bad, cyxwiz::CoxTies::Efron);
        Check(!fit.success && fit.error.find("L1 share") != std::string::npos,
              "an L1 share of " + Figure(bad) + ": expected a refusal naming the L1 share, found " +
                  (fit.success ? std::string("a fit") : "'" + fit.error + "'"));
    }
}

}  // namespace

int main() {
    // 1. The tables: tied times (a grid of 0.5) with 300 rows and 6 features,
    // untied with 200 rows and 7, and a small one (150 rows, 5 features, a
    // grid of 1) for the independent solver. Zeros in beta: no effect.
    const Table tied = MakeTable("300 rows with tied times", 274u, 300, {0.9, -0.7, 0.0, 0.5, 0.0, 0.0}, 0.5);
    const Table untied = MakeTable("200 rows without ties", 2743u, 200, {0.6, 0.0, -0.8, 0.0, 0.3, 0.0, 0.0}, 0.0);
    const Table small = MakeTable("150 rows, 5 features", 27433u, 150, {0.8, 0.0, -0.5, 0.0, 0.0}, 1.0);

    size_t tied_times = 0;
    for (size_t i = 0; i < tied.times.size(); ++i)
        for (size_t j = i + 1; j < tied.times.size() && tied_times == 0; ++j)
            tied_times += tied.events[i] != 0.0 && tied.events[j] != 0.0 && tied.times[i] == tied.times[j] ? 1 : 0;
    Check(tied_times > 0, "the tied table holds events that share a time");

    CheckRefusals(tied);
    CheckOptimality({tied, untied});
    CheckIndependentSolver(small);
    double with_zeros_penalizer = 0.0;
    CheckExactZerosAndStandardErrors(tied, with_zeros_penalizer);
    CheckL1ShareZero(tied);
    CheckL1ShareZero(untied);
    CheckLogPartialHazard(tied, with_zeros_penalizer);

    if (g_failures == 0) std::cout << "test_cox_model_l1: all checks passed\n";
    else std::cerr << "test_cox_model_l1: " << g_failures << " checks failed\n";
    return g_failures ? 1 : 0;
}
