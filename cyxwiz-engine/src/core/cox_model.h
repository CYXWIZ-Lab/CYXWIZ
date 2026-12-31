#pragma once

// The classic Cox proportional hazards model (TOFIX269 269.2): a penalised Cox
// regression fitted by Newton-Raphson on the partial likelihood, exactly as
// lifelines' CoxPHFitter(penalizer=p, l1_ratio=r) fits it (with a value near 0
// where this fit gives exactly 0). Pure host code in float64 (a classic fit, like the regression and
// statistics answers); the Cox Model node hands it features read as float32
// (cox_model_operator.cpp).
//
// What is fitted (lifelines' objective, which the penalizer's meaning follows):
//   - each feature is standardised over the fitted rows: (x - mean) / sd, sd
//     with n - 1;
//   - b maximises
//       ll(b) - n * penalizer * (0.5 * (1 - l1_ratio) * ||b||_2^2 + l1_ratio * ||b||_1)
//     on the standardised features, ll the log partial likelihood (summed
//     over the events) with Efron's or Breslow's handling of tied times; so
//     the penalty is per row and on standardised coefficients: the same
//     penalizer means the same shrinkage for any number of rows and any
//     feature scale. The half is on the L2 part only: the elastic net as
//     lifelines' code and scikit-learn have it (lifelines' documentation
//     writes the half on both parts; its code, which this follows, does not);
//   - the L1 share (TOFIX274 274.3) sets weak features' coefficients to
//     exactly 0: this fit solves the stated objective exactly (proximal
//     Newton: each step minimises the quadratic model of ll plus the L1 term
//     by coordinate descent). lifelines smooths the absolute value, ever
//     more sharply with each step, so it leaves such a coefficient near 0
//     (about 1e-12 at a tight precision), never exactly 0; its other
//     coefficients, its standard errors and its penalised log-likelihood are
//     this fit's (lifelines 0.30.3, test_computation_truth_time_to_event).
//     At L1 share 0 the fit takes the same Newton steps as before;
//   - the coefficients are b / sd (per unit of each feature), the hazard
//     ratios exp(coefficient), the variance the inverse of the negative
//     penalised Hessian of the smooth part (ll and the L2 term) scaled back
//     by sd_i * sd_j; standard error its diagonal's root, z = coefficient /
//     standard error, p = P(chi2(1) > z^2) (two-sided normal). With an L1
//     share the variance is that of the features whose coefficient is not 0,
//     as if that set had been chosen beforehand; a coefficient the L1 part
//     set to 0 has none.
//   - a row's risk is its log partial hazard (x - mean) . coefficients, the
//     fitted rows' means: higher = the event is expected sooner (lifelines'
//     predict_log_partial_hazard).
//   - a feature with one value in every fitted row cannot move the partial
//     likelihood (it adds the same to every row's log risk): it is left out of
//     the fit with coefficient 0, and the others are the fit without it (a
//     fold of a cross-validation can hold one value of a column that varies
//     over the table). Only a fit whose features all hold one value is
//     refused (TOFIX272 272.3, owner).
//
// Ties: Efron (lifelines' and R's default) or Breslow (the Cox Loss's). With
// no tied event times the two are the same.

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

enum class CoxTies { Efron, Breslow };

struct CoxFitOptions {
    double penalizer = 0.0;  // >= 0, lifelines' penalizer
    double l1_ratio = 0.0;   // 0..1, the part of the penalizer that is L1 (0 = all L2)
    CoxTies ties = CoxTies::Efron;
    int max_iter = 100;      // Newton-Raphson steps at most
    double tol = 1e-9;       // converged when Newton's full step moves no standardised coefficient by this much
};

struct CoxFit {
    bool success = false;
    std::string error;  // in words for any dataset, when !success

    std::vector<double> coef;            // per unit of each feature
    std::vector<double> hazard_ratio;    // exp(coef)
    std::vector<double> standard_error;  // of coef
    std::vector<double> z;               // coef / standard_error
    std::vector<double> p_value;         // two-sided
    std::vector<double> mean;            // the fitted rows' feature means (the risk is centred on them)
    std::vector<double> sd;              // the fitted rows' feature standard deviations (n - 1)

    // Log partial likelihood at the fit, and the objective: it minus the
    // penalty, both parts (lifelines' log_likelihood_ is the penalised one).
    double log_likelihood = 0.0;
    double penalised_log_likelihood = 0.0;

    size_t rows = 0;
    size_t events = 0;
    int iterations = 0;
    // Newton's full step fell below tol. Not converged (the fit is still
    // given): max_iter steps were taken, or no step along Newton's direction
    // raised the objective; `not_converged` says which, in words.
    bool converged = false;
    std::string not_converged;

    // The features (indices) with one value in every fitted row: left out of
    // the fit, coefficient 0, hazard ratio 1, no standard error, z or p-value
    // (NaN).
    std::vector<size_t> left_out;
    // Read like a left-out feature (coefficient 0, hazard ratio 1, NaN
    // standard error, z and p-value), never one of them.
    std::vector<size_t> zeroed;  // features (indices) the L1 part set to exactly 0
};

// `x` is [rows][features]; one time (> 0) and one event (0 / 1) per row,
// already checked by the caller (TimeToEventCheck). Refuses, in words: no
// rows, no feature, no event, a penalizer below 0 or an L1 share outside 0..1,
// a value that is not a finite number, features that all hold one value in
// every row (named by `feature_names` when given; one of several is left out
// instead, see CoxFit::left_out), and a fit whose Hessian cannot be inverted
// (collinear features, or a feature that separates the events: a penalizer
// helps). With an L1 share and a penalizer above 0 the steps need no inverse,
// so only the variance of the coefficients that are not 0 can refuse.
CoxFit FitCoxModel(const std::vector<std::vector<double>>& x, const std::vector<double>& times,
                   const std::vector<double>& events, const CoxFitOptions& options,
                   const std::vector<std::string>& feature_names = {});

// Each row's log partial hazard (x - mean) . coef: NaN for a row without a
// value (NaN), infinite for one with an infinite value (NaN when two of them
// cancel). A feature whose coefficient is 0 (left out of the fit, or set to 0
// by the L1 part) adds nothing: a row with no value in it keeps its risk.
std::vector<double> CoxLogPartialHazard(const std::vector<std::vector<double>>& x, const std::vector<double>& coef,
                                        const std::vector<double>& mean);

// The gradient of each row's margin (its log risk) under the Breslow partial
// likelihood, for a model that learns margins themselves instead of
// coefficients (Gradient Boosting's time-to-event objective, TOFIX274
// 274.2b2). The loss is the negative log partial likelihood summed over the
// events, not their mean. With w = exp(margin), S_k the sum of w over the rows
// with a time of t_k or later (rows with a tied time share one risk set) and
// d_k the events at t_k, over the event times t_k <= the row's time:
//     R = sum d_k / S_k,  Q = sum d_k / S_k^2
//     g = w R - event,    h = w R - w^2 Q  (the Hessian's diagonal).
// A constant added to every margin changes neither: the largest margin is
// taken out of the exponent, as the Cox fit does.
class CoxRowGradients {
public:
    // One time and one event (0 / 1) per row, already checked by the caller.
    // The rows are sorted by time here, once for every call of At.
    CoxRowGradients(const std::vector<double>& times, const std::vector<double>& events);

    // Every row's g and h at `margins` (one per row, in the rows' own order),
    // in time that grows with the rows. A finite h is never below 0. Margins
    // too far apart for a double (a risk set about 355 or more below the
    // largest margin: 1 / S^2 overflows) give values that are not finite: the
    // caller checks them.
    void At(const std::vector<double>& margins, std::vector<double>& g, std::vector<double>& h) const;

private:
    // Rows with one time.
    struct TiedRows {
        size_t begin = 0;     // into order_
        size_t end = 0;
        double events = 0.0;  // how many of them had the event
    };
    std::vector<size_t> order_;  // the rows by time, earliest first
    std::vector<TiedRows> times_;
    std::vector<double> events_;
};

// "1 iteration", "5 iterations".
std::string CoxIterations(int n);

// The words for the features a fit left out, as a part of the Cox Model's
// outcome line: "left out of the fit, one value in every row: 'flag'
// (coefficient 0)"; "" when it left none out. CoxLeftOutPart finds that part
// in an outcome line (a cross-validation fold's), "" when there is none.
std::string CoxLeftOutNote(const CoxFit& fit, const std::vector<std::string>& feature_names);
std::string CoxLeftOutPart(const std::string& outcome);

// The words for the coefficients the L1 part set to 0, as a part of the Cox
// Model's outcome line: "1 of 3 coefficients is 0", "2 of 3 coefficients are
// 0", out of the features not left out; "" when it set none to 0.
std::string CoxZeroedNote(const CoxFit& fit);

// "efron" / "breslow"; false for anything else.
bool ParseCoxTies(const std::string& text, CoxTies& out);
const char* CoxTiesName(CoxTies ties);

}  // namespace cyxwiz
