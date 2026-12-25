#pragma once

// The picture of a model's Test pairs (TOFIX251 251.21e): how the scores of the
// pairs of one class and those of two lie around the threshold. Run Test draws
// it, and Compare Voices with the score of its two voices marked
// (gui/pair_scores_view.h). No ImGui here.

#include "pair_scores.h"

#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct PairScoresChart {
    std::string title;       // "Scores of the Test pairs"
    std::string other_name;  // "different people", "different classes"
    std::string same_name;   // "the same person", "the same class"
    std::string axis;        // "cosine", "distance"
    double from = 0.0, to = 0.0;
    double threshold = 0.0;
    // The middle of each step, and each kind's pairs there: its fullest step
    // is 1, for there are far fewer pairs of one class than of two.
    std::vector<double> at, other, same;
    std::string help;  // hover text
    std::string note;  // "Early stopping and the best checkpoint follow the equal error rate."

    // One more pair, marked with its score.
    struct Mark {
        double score = 0.0;
        std::string text;  // "0.71"
        bool same = false;  // taken for one class
    };
    std::optional<Mark> mark;

    bool Empty() const { return at.empty(); }
};

// Empty when the scores have no counted steps.
PairScoresChart PairScoresChartOf(const PairScores& scores);

}  // namespace cyxwiz
