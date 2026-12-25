#pragma once

// The classic Cox proportional hazards model (TOFIX269 269.2): a penalised Cox
// regression fitted by Newton-Raphson on the partial likelihood, exactly as
// lifelines' CoxPHFitter(penalizer=p, l1_ratio=0) fits it. Pure host code in
// float64 (a classic fit, like the regression and statistics answers); the
// Cox Model node hands it features read as float32 (cox_model_operator.cpp).
//
// What is fitted (lifelines' objective, which the penalizer's meaning follows):
//   - each feature is standardised over the fitted rows: (x - mean) / sd, sd
//     with n - 1;
//   - b maximises  ll(b) - n * penalizer * 0.5 * ||b||^2  on the standardised
//     features, ll the log partial likelihood (summed over the events) with
//     Efron's or Breslow's handling of tied times; so the penalty is per row
//     and on standardised coefficients: the same penalizer means the same
//     shrinkage for any number of rows and any feature scale;
//   - the coefficients are b / sd (per unit of each feature), the hazard
//     ratios exp(coefficient), the variance the inverse of the negative
//     penalised Hessian scaled back by sd_i * sd_j; standard error its
//     diagonal's root, z = coefficient / standard error, p = P(chi2(1) > z^2)
//     (two-sided normal).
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
    double penalizer = 0.0;  // >= 0, lifelines' penalizer (L2 only)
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

    // Log partial likelihood at the fit, and with the penalty taken off
    // (lifelines' log_likelihood_ is the penalised one).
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
};

// `x` is [rows][features]; one time (> 0) and one event (0 / 1) per row,
// already checked by the caller (TimeToEventCheck). Refuses, in words: no
// rows, no feature, no event, a value that is not a finite number, features
// that all hold one value in every row (named by `feature_names` when
// given; one of several is left out instead, see CoxFit::left_out), and a
// fit whose Hessian cannot be inverted (collinear features, or a feature that
// separates the events: a penalizer helps).
CoxFit FitCoxModel(const std::vector<std::vector<double>>& x, const std::vector<double>& times,
                   const std::vector<double>& events, const CoxFitOptions& options,
                   const std::vector<std::string>& feature_names = {});

// Each row's log partial hazard (x - mean) . coef; NaN for a row with a value
// that is not a finite number. The features in `left_out` (CoxFit::left_out)
// add nothing: a row with no value in one keeps its risk.
std::vector<double> CoxLogPartialHazard(const std::vector<std::vector<double>>& x, const std::vector<double>& coef,
                                        const std::vector<double>& mean, const std::vector<size_t>& left_out = {});

// "efron" / "breslow"; false for anything else.
// "1 iteration", "5 iterations".
std::string CoxIterations(int n);

// The words for the features a fit left out, as a part of the Cox Model's
// outcome line: "left out of the fit, one value in every row: 'flag'
// (coefficient 0)"; "" when it left none out. CoxLeftOutPart finds that part
// in an outcome line (a cross-validation fold's), "" when there is none.
std::string CoxLeftOutNote(const CoxFit& fit, const std::vector<std::string>& feature_names);
std::string CoxLeftOutPart(const std::string& outcome);

bool ParseCoxTies(const std::string& text, CoxTies& out);
const char* CoxTiesName(CoxTies ties);

}  // namespace cyxwiz
