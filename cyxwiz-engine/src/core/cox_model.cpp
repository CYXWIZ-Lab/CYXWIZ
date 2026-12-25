#include "cox_model.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace cyxwiz {

namespace {

// The log partial likelihood, its gradient and Hessian (row-major d x d) at
// `b`, of the standardised rows `z` sorted by time (latest last). Rows are
// walked latest first; each run of equal times joins the risk set, then its
// events are scored (Efron: the l-th of m tied events sees the tied events'
// risks scaled by 1 - l / m; Breslow: all of them). The risks are shifted by
// the largest log risk so exp never overflows; the shift is added back to
// every log term.
struct CoxTerms {
    double ll = 0.0;
    std::vector<double> gradient;
    std::vector<double> hessian;
};

CoxTerms Evaluate(const std::vector<double>& z, size_t n, size_t d, const std::vector<double>& times,
                  const std::vector<double>& events, const std::vector<double>& b, CoxTies ties) {
    CoxTerms t;
    t.gradient.assign(d, 0.0);
    t.hessian.assign(d * d, 0.0);

    std::vector<double> eta(n, 0.0);
    double shift = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        double v = 0.0;
        for (size_t k = 0; k < d; ++k) v += z[i * d + k] * b[k];
        eta[i] = v;
        shift = (std::max)(shift, v);
    }

    double risk_phi = 0.0, tie_phi = 0.0;
    std::vector<double> risk_x(d, 0.0), tie_x(d, 0.0), death_x(d, 0.0);
    std::vector<double> risk_xx(d * d, 0.0), tie_xx(d * d, 0.0);
    std::vector<double> numer(d), s(d);

    size_t i = n;
    while (i > 0) {
        // The run of rows with time times[i - 1] (sorted: they sit together).
        const double time = times[i - 1];
        size_t m = 0;
        double death_eta = 0.0;
        while (i > 0 && times[i - 1] == time) {
            --i;
            const double phi = std::exp(eta[i] - shift);
            const double* row = &z[i * d];
            risk_phi += phi;
            for (size_t a = 0; a < d; ++a) {
                risk_x[a] += phi * row[a];
                for (size_t c = 0; c < d; ++c) risk_xx[a * d + c] += phi * row[a] * row[c];
            }
            if (events[i] != 0.0) {
                ++m;
                death_eta += eta[i];
                tie_phi += phi;
                for (size_t a = 0; a < d; ++a) {
                    death_x[a] += row[a];
                    tie_x[a] += phi * row[a];
                    for (size_t c = 0; c < d; ++c) tie_xx[a * d + c] += phi * row[a] * row[c];
                }
            }
        }
        if (m == 0) continue;

        t.ll += death_eta;
        for (size_t a = 0; a < d; ++a) t.gradient[a] += death_x[a];
        for (size_t l = 0; l < m; ++l) {
            const double f = ties == CoxTies::Efron ? static_cast<double>(l) / static_cast<double>(m) : 0.0;
            const double denom = risk_phi - f * tie_phi;
            t.ll -= std::log(denom) + shift;
            for (size_t a = 0; a < d; ++a) {
                numer[a] = risk_x[a] - f * tie_x[a];
                s[a] = numer[a] / denom;
                t.gradient[a] -= s[a];
            }
            for (size_t a = 0; a < d; ++a)
                for (size_t c = 0; c < d; ++c)
                    t.hessian[a * d + c] += s[a] * s[c] - (risk_xx[a * d + c] - f * tie_xx[a * d + c]) / denom;
        }
        tie_phi = 0.0;
        std::fill(tie_x.begin(), tie_x.end(), 0.0);
        std::fill(death_x.begin(), death_x.end(), 0.0);
        std::fill(tie_xx.begin(), tie_xx.end(), 0.0);
    }
    return t;
}

// Cholesky factor L (row-major, lower) of the symmetric matrix `a`; false when
// it is not positive definite.
bool Cholesky(const std::vector<double>& a, size_t d, std::vector<double>& l) {
    l.assign(d * d, 0.0);
    for (size_t j = 0; j < d; ++j) {
        double diagonal = a[j * d + j];
        for (size_t k = 0; k < j; ++k) diagonal -= l[j * d + k] * l[j * d + k];
        if (!(diagonal > 0.0) || !std::isfinite(diagonal)) return false;
        const double root = std::sqrt(diagonal);
        l[j * d + j] = root;
        for (size_t i = j + 1; i < d; ++i) {
            double v = a[i * d + j];
            for (size_t k = 0; k < j; ++k) v -= l[i * d + k] * l[j * d + k];
            l[i * d + j] = v / root;
        }
    }
    return true;
}

// x with L L' x = rhs.
std::vector<double> CholeskySolve(const std::vector<double>& l, size_t d, const std::vector<double>& rhs) {
    std::vector<double> y(rhs);
    for (size_t i = 0; i < d; ++i) {
        for (size_t k = 0; k < i; ++k) y[i] -= l[i * d + k] * y[k];
        y[i] /= l[i * d + i];
    }
    for (size_t i = d; i-- > 0;) {
        for (size_t k = i + 1; k < d; ++k) y[i] -= l[k * d + i] * y[k];
        y[i] /= l[i * d + i];
    }
    return y;
}

std::string FeatureName(const std::vector<std::string>& names, size_t k) {
    return k < names.size() ? "'" + names[k] + "'" : "number " + std::to_string(k + 1);
}

}  // namespace

CoxFit FitCoxModel(const std::vector<std::vector<double>>& x, const std::vector<double>& times,
                   const std::vector<double>& events, const CoxFitOptions& options,
                   const std::vector<std::string>& feature_names) {
    CoxFit fit;
    const size_t n = x.size();
    if (n == 0) return fit.error = "there are no rows to fit", fit;
    const size_t width = x.front().size();
    if (width == 0) return fit.error = "there is no feature column", fit;
    if (times.size() != n || events.size() != n)
        return fit.error = "the time and event columns do not have one value per row", fit;
    if (!(options.penalizer >= 0.0) || !std::isfinite(options.penalizer))
        return fit.error = "the penalizer must be a number of 0 or more", fit;
    if (n < 2) return fit.error = "a Cox model needs at least two rows", fit;

    for (size_t i = 0; i < n; ++i) {
        if (x[i].size() != width) return fit.error = "the rows do not all have the same number of features", fit;
        if (!(times[i] > 0.0) || !std::isfinite(times[i])) return fit.error = "a time is not a number above 0", fit;
        if (events[i] != 0.0 && events[i] != 1.0) return fit.error = "an event is not 0 or 1", fit;
        fit.events += events[i] != 0.0 ? 1 : 0;
    }
    if (fit.events == 0) return fit.error = "the rows hold no event (1): a Cox model needs at least one", fit;
    for (size_t k = 0; k < width; ++k) {
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) bad += std::isfinite(x[i][k]) ? 0 : 1;
        if (bad > 0)
            return fit.error = "the feature " + FeatureName(feature_names, k) + " has " + std::to_string(bad) +
                               " rows with no value or one that is not a number; fill or drop them first",
                   fit;
    }

    // Standardise (lifelines: pandas mean and std with n - 1). A feature with
    // one value in every row adds the same to every row's log risk, so it
    // cannot move the partial likelihood: it is left out of the fit
    // (coefficient 0), and the others come out as a fit without it.
    fit.rows = n;
    fit.mean.assign(width, 0.0);
    fit.sd.assign(width, 0.0);
    std::vector<size_t> kept;
    for (size_t k = 0; k < width; ++k) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += x[i][k];
        const double mean = sum / static_cast<double>(n);
        double squares = 0.0;
        for (size_t i = 0; i < n; ++i) squares += (x[i][k] - mean) * (x[i][k] - mean);
        fit.mean[k] = mean;
        fit.sd[k] = std::sqrt(squares / static_cast<double>(n - 1));
        (fit.sd[k] > 0.0 ? kept : fit.left_out).push_back(k);
    }
    if (kept.empty()) {
        std::string names;
        for (size_t k = 0; k < width; ++k) names += (k ? ", " : "") + FeatureName(feature_names, k);
        return fit.error = (width == 1 ? "the feature " + names + " has" : "every feature (" + names + ") has") +
                           " the same value in every row, so nothing is left to fit; give the model a feature "
                           "whose values differ",
               fit;
    }

    // Rows sorted by time (stable), standardised: the d features fitted.
    const size_t d = kept.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return times[a] < times[b]; });
    std::vector<double> z(n * d), t(n), e(n);
    for (size_t r = 0; r < n; ++r) {
        const size_t i = order[r];
        t[r] = times[i];
        e[r] = events[i];
        for (size_t c = 0; c < d; ++c) z[r * d + c] = (x[i][kept[c]] - fit.mean[kept[c]]) / fit.sd[kept[c]];
    }

    const double ridge = static_cast<double>(n) * options.penalizer;  // n * penalizer
    auto penalised = [&](const CoxTerms& terms, const std::vector<double>& b) {
        double squares = 0.0;
        for (const double v : b) squares += v * v;
        return terms.ll - 0.5 * ridge * squares;
    };

    std::vector<double> b(d, 0.0), l;
    CoxTerms terms = Evaluate(z, n, d, t, e, b, options.ties);
    double value = penalised(terms, b);
    const std::string not_invertible =
        "the fit cannot go on: some features are collinear (one is a mix of others) or a feature separates the "
        "events; leave such features out or raise the penalizer";
    for (int iteration = 1; iteration <= options.max_iter; ++iteration) {
        std::vector<double> gradient(terms.gradient), negative(d * d);
        for (size_t a = 0; a < d; ++a) {
            gradient[a] -= ridge * b[a];
            for (size_t c = 0; c < d; ++c) negative[a * d + c] = -terms.hessian[a * d + c];
            negative[a * d + a] += ridge;
        }
        if (!Cholesky(negative, d, l)) return fit.error = not_invertible, fit;
        const std::vector<double> delta = CholeskySolve(l, d, gradient);
        double largest = 0.0;
        for (const double v : delta) largest = (std::max)(largest, std::abs(v));
        if (!std::isfinite(largest)) return fit.error = not_invertible, fit;
        fit.iterations = iteration;

        // Newton's step, halved while it lowers the objective.
        double step = 1.0;
        std::vector<double> next(d);
        CoxTerms next_terms;
        double next_value = -INFINITY;
        bool accepted = false;
        for (int halving = 0; halving < 40 && !accepted; ++halving, step *= 0.5) {
            for (size_t k = 0; k < d; ++k) next[k] = b[k] + step * delta[k];
            next_terms = Evaluate(z, n, d, t, e, next, options.ties);
            next_value = penalised(next_terms, next);
            accepted = std::isfinite(next_value) && next_value >= value - 1e-12 * std::abs(value);
        }
        if (!accepted) {
            // No step along Newton's direction raises the objective: b stays.
            // At the optimum (the full step below tol) that is rounding, and
            // the fit converged; otherwise it stops short, and says so.
            fit.converged = largest < options.tol;
            if (!fit.converged)
                fit.not_converged = "stopped after " + CoxIterations(iteration) +
                                    ": no step raised the likelihood; scale the features or raise the penalizer";
            break;
        }
        b = next;
        terms = std::move(next_terms);
        value = next_value;
        if (largest < options.tol) {
            fit.converged = true;
            break;
        }
    }
    if (!fit.converged && fit.not_converged.empty())
        fit.not_converged = "did not converge in " + CoxIterations(options.max_iter) +
                            ": a coefficient keeps growing, as when a feature separates the rows whose "
                            "event happened from the others; raise the penalizer or leave the feature out";

    // The variance from the penalised Hessian at the fit.
    std::vector<double> negative(d * d);
    for (size_t a = 0; a < d; ++a) {
        for (size_t c = 0; c < d; ++c) negative[a * d + c] = -terms.hessian[a * d + c];
        negative[a * d + a] += ridge;
    }
    if (!Cholesky(negative, d, l)) return fit.error = not_invertible, fit;
    // Each feature's figures, per unit of it; one left out has coefficient 0
    // (hazard ratio 1) and no standard error, z or p-value.
    fit.coef.assign(width, 0.0);
    fit.hazard_ratio.assign(width, 1.0);
    fit.standard_error.assign(width, NAN);
    fit.z.assign(width, NAN);
    fit.p_value.assign(width, NAN);
    for (size_t c = 0; c < d; ++c) {
        const size_t k = kept[c];
        std::vector<double> unit(d, 0.0);
        unit[c] = 1.0;
        const double variance = CholeskySolve(l, d, unit)[c] / (fit.sd[k] * fit.sd[k]);
        fit.coef[k] = b[c] / fit.sd[k];
        fit.hazard_ratio[k] = std::exp(fit.coef[k]);
        fit.standard_error[k] = std::sqrt(variance);
        fit.z[k] = fit.coef[k] / fit.standard_error[k];
        fit.p_value[k] = std::erfc(std::abs(fit.z[k]) / std::sqrt(2.0));
    }
    fit.log_likelihood = terms.ll;
    fit.penalised_log_likelihood = value;
    fit.success = true;
    return fit;
}

std::vector<double> CoxLogPartialHazard(const std::vector<std::vector<double>>& x, const std::vector<double>& coef,
                                        const std::vector<double>& mean, const std::vector<size_t>& left_out) {
    std::vector<char> used(coef.size(), 1);
    for (const size_t k : left_out)
        if (k < used.size()) used[k] = 0;
    std::vector<double> risk(x.size(), NAN);
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i].size() != coef.size() || mean.size() != coef.size()) continue;
        double v = 0.0;
        for (size_t k = 0; k < coef.size(); ++k)
            if (used[k]) v += (x[i][k] - mean[k]) * coef[k];
        risk[i] = v;  // NaN when a value is not finite
    }
    return risk;
}

std::string CoxIterations(int n) { return std::to_string(n) + (n == 1 ? " iteration" : " iterations"); }

namespace {
constexpr const char* kLeftOutLead = "left out of the fit, one value in every row: ";
constexpr const char* kLeftOutTail = " (coefficient 0)";
}  // namespace

std::string CoxLeftOutNote(const CoxFit& fit, const std::vector<std::string>& feature_names) {
    if (fit.left_out.empty()) return {};
    std::string names;
    for (const size_t k : fit.left_out) names += (names.empty() ? "" : ", ") + FeatureName(feature_names, k);
    return kLeftOutLead + names + kLeftOutTail;
}

std::string CoxLeftOutPart(const std::string& outcome) {
    const size_t at = outcome.find(kLeftOutLead);
    if (at == std::string::npos) return {};
    const size_t end = outcome.find(kLeftOutTail, at);
    return end == std::string::npos ? std::string() : outcome.substr(at, end + std::string(kLeftOutTail).size() - at);
}

bool ParseCoxTies(const std::string& text, CoxTies& out) {
    if (text == "efron") return out = CoxTies::Efron, true;
    if (text == "breslow") return out = CoxTies::Breslow, true;
    return false;
}

const char* CoxTiesName(CoxTies ties) { return ties == CoxTies::Efron ? "efron" : "breslow"; }

}  // namespace cyxwiz
