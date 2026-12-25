#pragma once

// The equal error rate of a model over the pairs of a part's rows, with the
// pairs counted by how alike they are (TOFIX251 251.21e): Run Test's picture
// "Scores of the Test pairs", the test export, and pair_scores.json beside a
// checkpoint, where a comparison of two new recordings reads the threshold and
// how sure a score is. metric_learning_evaluation.h measures them
// (PairScoresOf).

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// How many steps the picture counts the pairs in.
inline constexpr size_t kPairScoreSteps = 40;

struct PairScores {
    bool cosine = true;   // the higher, the more alike; else a distance: the lower
    bool people = false;  // the classes are people (recordings)
    size_t rows = 0;
    size_t classes = 0;
    uint64_t same_pairs = 0;   // of one class
    uint64_t other_pairs = 0;  // of two
    double equal_error_rate = 0.0;  // 0..1
    double threshold = 0.0;         // the cosine or the distance where the two errors are equal
    double min_detection_cost = 0.0;
    // The pairs by their cosine or distance, in equal steps from `from` to `to`.
    double from = 0.0, to = 0.0;
    std::vector<uint64_t> same, other;

    uint64_t Pairs() const { return same_pairs + other_pairs; }
    // The two rows of a pair with this cosine or distance are taken for one class.
    bool TakesForOne(double value) const { return cosine ? value >= threshold : value <= threshold; }
};

std::string PairScoresToJson(const PairScores& scores);
// nullopt, with `error`, when the text is not what PairScoresToJson writes.
std::optional<PairScores> PairScoresFromJson(const std::string& text, std::string& error);

}  // namespace cyxwiz
