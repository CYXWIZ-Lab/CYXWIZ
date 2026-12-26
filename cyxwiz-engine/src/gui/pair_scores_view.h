#pragma once

// Draws the picture of a model's Test pairs (core/pair_scores_chart.h) for Run
// Test and for Compare Voices.

#include "../core/pair_scores_chart.h"

namespace cyxwiz::pair_scores_view {

// The chart's title and what its colours are, on as many lines as they need.
void Key(const PairScoresChart& chart);
// The two kinds of pairs with the threshold between them, over the whole
// width, and the marked pair on the axis.
void Plot(const char* id, const PairScoresChart& chart, float height);

}  // namespace cyxwiz::pair_scores_view
