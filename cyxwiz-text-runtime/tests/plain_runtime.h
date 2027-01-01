#pragma once

// A plan computed with plain loops in double precision, one step after the
// other as plan.h says them. Slow on purpose: what the module must give.

#include "model.h"
#include "plan.h"

#include <cstdint>
#include <vector>

// The scores after every token of the text, one row of `score_width` numbers for each.
std::vector<std::vector<double>> PlainScores(const cyxwiz::text_runtime::Plan& plan, const Weights& weights, const std::vector<int64_t>& tokens);

// What an activation makes of x.
double PlainActivation(cyxwiz::text_runtime::Activation activation, double alpha, double x);
