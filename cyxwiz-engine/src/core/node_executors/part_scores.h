#pragma once

// A model step's score on each part of its table (the Train, Validation and
// Test rows a Data Split marked, or every row), written as the outcome line
// the node shows after a run:
//   "Train accuracy 0.932 (1,050 rows)", "validation 0.884 (225 rows)" and
//   "test 0.871 (225 rows)", joined by kOutcomeSeparator (a middle dot)
// and, on a table no Data Split marked, "accuracy 0.932 (1,500 rows)". The
// step gives the metric's name and a function that scores a set of rows and
// writes the score; the helper reads the partition column, leaves out a part
// with no rows and writes the line. The step adds its own size part ("100
// rounds") with AppendOutcomePart.

#include <arrow/api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// The separator between the parts of an outcome line (a middle dot).
inline constexpr const char* kOutcomeSeparator = " \xC2\xB7 ";

// The score of one part.
struct PartScore {
    // The rows the score counts (rows with a label, say); a part with none is
    // left out of the line.
    size_t rows = 0;
    // The score, or none when the rows give no score.
    std::optional<double> value;
    // The score as the line writes it ("0.932"), or the words that stand for
    // a score the rows do not give ("no comparable pairs").
    std::string text;
};

// Scores the rows with these indices (into the table the helper was given,
// in table order).
using PartScorer = std::function<PartScore(const std::vector<int64_t>& rows)>;

struct PartScores {
    // The parts joined by kOutcomeSeparator, or empty when no part has rows.
    std::string line;
    // Each part's score (0 Train, 1 Validation, 2 Test); on an unmarked table
    // the score of every row is at 0.
    std::array<std::optional<double>, 3> values;
};

// Scores each part of `table`. A row whose partition is empty belongs to no
// part.
arrow::Result<PartScores> ScoreEachPart(const std::shared_ptr<arrow::Table>& table,
                                        const std::string& metric,
                                        const PartScorer& score);

// A score between 0 and 1 as outcome lines write it: three decimals.
std::string ThreeDecimals(double value);

// Adds `part` to an outcome line, after a separator when the line is not empty.
void AppendOutcomePart(std::string& line, const std::string& part);

} // namespace cyxwiz
